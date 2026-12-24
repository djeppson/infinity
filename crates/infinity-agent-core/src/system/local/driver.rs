//! The per-thread driver loop used by local (resident) agent systems.
//!
//! One driver owns one thread: it batches inputs from the thread's
//! channel, runs [`Thread::step`]s, interrupts an in-flight completion when
//! user text arrives, defers synthetic events while a tool call is pending,
//! triggers auto-compaction, and idles out when there is nothing left to
//! wait for. The [router](super::router) respawns a driver when new input
//! arrives for an idle thread.

use rap_protocol::ThreadId;
use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use tokio::sync::{mpsc, oneshot};

use crate::message::{InputMessage, InputMessageContent, SyntheticKind, TaggedSyntheticKind};
use crate::traits::{ConversationStore, StateStore};
use infinity_provider_protocol::message::UserContent;
use rap_client::http::HttpClient;

use super::sender::ChannelSender;
use crate::system::builder::SystemInner;
use crate::system::defer::InMemoryDeferQueue;
use crate::system::events::AgentEvent;
use crate::system::observer::ThreadObserver;
use crate::system::thread::{StepOutcome, Thread, is_user_text_input};

type BoxError = Box<dyn std::error::Error + Send + Sync>;

type StepFuture<'a> = Pin<Box<dyn Future<Output = Result<StepOutcome, BoxError>> + 'a>>;

/// An in-flight step paired with its cancellation handle. Keeping the two in
/// one value makes it impossible for them to desynchronize: interrupting the
/// step consumes both, and dropping the pair (e.g. on driver teardown) drops
/// the sender, which the step observes as a cancellation.
struct InFlightStep<'a> {
    fut: StepFuture<'a>,
    cancel_tx: oneshot::Sender<()>,
}

impl InFlightStep<'_> {
    /// Interrupt the step and wait for it to wind down. The cancellation
    /// path flushes whatever streamed so far to the store before returning,
    /// so no partial turn is lost. Inputs the model produced no output for
    /// stay in memory (unpersisted) and are re-sent on the next round.
    async fn cancel(self) -> Result<StepOutcome, BoxError> {
        let _ = self.cancel_tx.send(());
        self.fut.await
    }
}

/// Set of thread IDs with a live driver.
pub type ActiveThreads = Arc<Mutex<HashSet<ThreadId>>>;

/// A transition in one thread driver's liveness.
///
/// For one driver, [`ThreadLifecycleState::Live`] is always reported before
/// its matching [`ThreadLifecycleState::Idle`]. Because drivers respawn on
/// demand, one thread can report many live/idle pairs over its lifetime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadLifecycleEvent {
    /// The thread whose driver changed state.
    pub thread_id: ThreadId,
    /// The driver's new lifecycle state.
    pub state: ThreadLifecycleState,
}

/// One thread driver's current liveness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadLifecycleState {
    /// The driver spawned and is processing input or waiting on in-flight work.
    Live,
    /// The driver exited because no work is queued or expected. Active
    /// subscriptions may still respawn it when an event arrives.
    Idle,
}

/// The mutable input state a driver loop owns: queued inputs, the input and
/// subscription receivers, and whether the subscription channel has closed.
/// Bundled so batch preparation and parking take one `&mut` instead of four.
struct DriverInputs<O: ThreadObserver> {
    pending_batch: Vec<(InputMessage, String)>,
    rx: mpsc::UnboundedReceiver<(InputMessage, String)>,
    subscribe_rx: mpsc::UnboundedReceiver<(O::SubscribeRequest, oneshot::Sender<()>)>,
    subscribe_closed: bool,
}

pub(crate) async fn drive_thread<C, S, H, O>(
    inner: Rc<SystemInner<C, S, ChannelSender, H>>,
    thread_id: ThreadId,
    rx: mpsc::UnboundedReceiver<(InputMessage, String)>,
    subscribe_rx: mpsc::UnboundedReceiver<(O::SubscribeRequest, oneshot::Sender<()>)>,
    observer: O,
    active_threads: ActiveThreads,
    lifecycle_tx: mpsc::UnboundedSender<ThreadLifecycleEvent>,
) where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
    O: ThreadObserver + 'static,
{
    active_threads
        .lock()
        .expect("bug: mutex poisoned")
        .insert(thread_id.to_owned());
    // Report liveness transitions at the same two points where
    // `active_threads` changes, so the channel and the set can never
    // disagree about a driver's state.
    let _ = lifecycle_tx.send(ThreadLifecycleEvent {
        thread_id: thread_id.clone(),
        state: ThreadLifecycleState::Live,
    });
    let _guard = DriverGuard {
        thread_id: thread_id.clone(),
        active_threads,
        lifecycle_tx,
    };

    // Compaction threads inherit their parent's history, so their first
    // completion already reports a parent-sized token total. They must be
    // exempt from the auto-compaction trigger below, or every completion
    // spawns a nested compaction child (each inheriting the whole ancestor
    // chain) until the prompt crosses the backend ceiling and the chain
    // deadlocks unclosed. A compaction child only ever needs uninterrupted
    // turns to summarize and `close_thread`.
    let is_compaction = match inner
        .conversation_store
        .is_compaction_thread(&thread_id)
        .await
    {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(%thread_id, "could not check compaction status: {e}");
            false
        }
    };

    // Drivers are short-lived: the parent idles out as soon as the
    // compaction spawn is handled, so a latch kept only in driver memory
    // resets on the next respawn and the still-uncompacted parent
    // re-triggers, spawning a duplicate compaction child. Re-derive it
    // from the store: a compaction child that is still open means a
    // compaction is already in flight for this thread.
    let mut compaction_triggered = match inner
        .conversation_store
        .has_open_compaction_child(&thread_id)
        .await
    {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(%thread_id, "could not check for open compaction child: {e}");
            false
        }
    };

    let thread = match Thread::load(inner.clone(), thread_id.clone()).await {
        Ok(t) => t,
        Err(e) => {
            observer.on_event(
                &thread_id,
                &AgentEvent::Info {
                    text: format!("Error: {e}"),
                },
            );
            return;
        }
    };

    let mut defer = InMemoryDeferQueue::new();
    // Inputs that queued up while a step was in flight (or were generated
    // internally, like the auto-compaction trigger). `subscribe_closed` is
    // set when subscribe_rx is closed, so selects stop polling it (a closed
    // channel is always ready and would otherwise spin).
    let mut inputs = DriverInputs {
        pending_batch: Vec::new(),
        rx,
        subscribe_rx,
        subscribe_closed: false,
    };
    let mut total_tokens: u64 = 0;

    let mut in_flight: Option<InFlightStep<'_>> = None;

    loop {
        let new_inputs: Vec<(InputMessage, String)> = if let Some(flight) = in_flight.as_mut() {
            tokio::select! {
                biased;

                res = &mut flight.fut => {
                    in_flight = None;
                    handle_step_result(
                        res,
                        &observer,
                        &thread_id,
                        &mut total_tokens,
                        &mut compaction_triggered,
                        is_compaction,
                        &mut inputs.pending_batch,
                    );
                    continue;
                },
                first = inputs.rx.recv() => {
                    let Some(first) = first else {
                        // Input channel closed — the system is shutting down.
                        // Interrupt the in-flight step and wait for it to wind
                        // down so pending history items are synced to the
                        // store.
                        let _ = in_flight
                            .take()
                            .expect("bug: in-flight step missing during shutdown")
                            .cancel()
                            .await;
                        return;
                    };
                    let mut batch = vec![first];
                    while let Ok(item) = inputs.rx.try_recv() {
                        batch.push(item);
                    }

                    if batch.iter().any(|(msg, _)| is_user_text_input(msg)) {
                        // User text interrupts the in-flight completion.
                        let res = in_flight
                            .take()
                            .expect("bug: in-flight step missing during interrupt")
                            .cancel()
                            .await;
                        handle_step_result(
                            res,
                            &observer,
                            &thread_id,
                            &mut total_tokens,
                            &mut compaction_triggered,
                            is_compaction,
                            &mut inputs.pending_batch,
                        );

                        let (mut user_inputs, non_user_inputs): (Vec<_>, Vec<_>) = batch
                            .into_iter()
                            .partition(|(msg, _)| is_user_text_input(msg));

                        // The marker records the interruption and settles a
                        // trailing tool call (see `render_history`).
                        let marker_id = format!("{}-interrupt", user_inputs[0].1);
                        let marker = (InputMessage::interrupt(thread_id.to_owned()), marker_id);
                        user_inputs.insert(0, marker);

                        inputs.pending_batch.extend(non_user_inputs);
                        user_inputs
                    } else {
                        inputs.pending_batch.extend(batch);
                        continue;
                    }
                },
                req = inputs.subscribe_rx.recv(), if !inputs.subscribe_closed => {
                    match req {
                        Some((req, ack)) => {
                            deliver_subscription(&observer, &thread, &thread_id, req, ack)
                        }
                        None => inputs.subscribe_closed = true,
                    }
                    continue;
                }
            }
        } else {
            let mut batch: Vec<(InputMessage, String)> = std::mem::take(&mut inputs.pending_batch);
            while let Ok(item) = inputs.rx.try_recv() {
                batch.push(item);
            }

            // Deferred events whose blocking tool call has been resolved must
            // be processed even if nothing else arrives.
            let defer_ready = !defer.is_empty() && thread.pending_active_tool_call().is_none();

            if batch.is_empty() && !defer_ready {
                match check_before_idle(&mut batch, &mut inputs, &observer, &thread, &thread_id) {
                    IdleDecision::Continue => {
                        // Input arrived after the initial drain but before the
                        // synchronous idle check. Keep this driver alive and
                        // process it instead of publishing a transient idle.
                    }
                    IdleDecision::Exit => {
                        tracing::info!("Thread {} going idle", thread_id);
                        return;
                    }
                    IdleDecision::AwaitInput => {
                        // Park until something arrives.
                        loop {
                            tokio::select! {
                                biased;
                                msg = inputs.rx.recv() => {
                                    match msg {
                                        Some(m) => {
                                            batch.push(m);
                                            break;
                                        }
                                        None => return,
                                    }
                                }
                                req = inputs.subscribe_rx.recv(), if !inputs.subscribe_closed => {
                                    match req {
                                        Some((req, ack)) => {
                                            deliver_subscription(&observer, &thread, &thread_id, req, ack)
                                        }
                                        None => inputs.subscribe_closed = true,
                                    }
                                }
                            }
                        }
                        while let Ok(item) = inputs.rx.try_recv() {
                            batch.push(item);
                        }
                    }
                }
            }

            batch
        };

        let Some(new_inputs) = prepare_batch(
            &inner.conversation_store,
            is_compaction,
            &thread,
            &thread_id,
            new_inputs,
            &mut inputs,
            &observer,
        )
        .await
        else {
            // Input channel closed while parked: system shutting down.
            return;
        };

        // Reset the compaction trigger (and the stale token count) once a
        // compaction round-trips — its thread's close report, which this
        // step applies: the next completion reports fresh usage.
        for (msg, _) in &new_inputs {
            match thread.is_compaction_report(msg).await {
                Ok(true) => {
                    compaction_triggered = false;
                    total_tokens = 0;
                }
                Ok(false) => {}
                Err(e) => tracing::warn!(
                    %thread_id,
                    "could not check for a compaction report: {e}"
                ),
            }
        }

        let batch = match thread.filter_deferrable(new_inputs, &mut defer).await {
            Ok(batch) => batch,
            Err(e) => {
                observer.on_event(
                    &thread_id,
                    &AgentEvent::Info {
                        text: format!("Error: {e}"),
                    },
                );
                continue;
            }
        };
        if batch.is_empty() {
            // Everything was deferred (or nothing arrived); wait for more input.
            continue;
        }

        let (cancel_tx, cancel_rx) = oneshot::channel::<()>();
        in_flight = Some(InFlightStep {
            fut: Box::pin(thread.step_no_defer(batch, &observer, cancel_rx)),
            cancel_tx,
        });
    }
}

/// Order a drained batch against any compaction already in flight for this
/// thread. A compaction child may still be summarizing while this driver has
/// fresh input (a respawn after idle exit, or input drained alongside the
/// spawn trigger). Running a completion on the still-uncompacted history
/// risks the overflow `recover_from_overflow` then answers by dropping the
/// user's input. So: compaction reports always go first (the step folds them
/// in order, and `compact()` rewrites history against the in-memory view), a
/// spawn trigger runs alone, and any other batch parks until the child's
/// report arrives. Compaction children themselves never park: they are the
/// summarizer.
///
/// The store check fails open: an `Err` from `has_open_compaction_child`
/// proceeds with the batch unparked rather than holding input hostage to a
/// broken store. Returns `None` if the input channel closes while parked
/// (system shutting down).
async fn prepare_batch<C, S, H, O>(
    store: &C,
    is_compaction: bool,
    thread: &Thread<C, S, ChannelSender, H>,
    thread_id: &ThreadId<str>,
    new_inputs: Vec<(InputMessage, String)>,
    inputs: &mut DriverInputs<O>,
    observer: &O,
) -> Option<Vec<(InputMessage, String)>>
where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
    O: ThreadObserver,
{
    if is_compaction {
        return Some(new_inputs);
    }
    let (reports, rest) = split_compaction_reports(thread, thread_id, new_inputs).await;
    if !reports.is_empty() {
        return Some(reports.into_iter().chain(rest).collect());
    }
    let (triggers, rest): (Vec<_>, Vec<_>) = rest
        .into_iter()
        .partition(|(msg, _)| is_compaction_trigger(msg));
    if !triggers.is_empty() {
        // Spawn alone: the child is not open yet, so the park check below
        // would pass and fold `rest` into the same step, completing on
        // uncompacted history.
        if !rest.is_empty() {
            inputs.pending_batch.extend(rest);
        }
        return Some(triggers);
    }
    match store.has_open_compaction_child(thread_id).await {
        Ok(true) => park_until_compaction_report(rest, inputs, observer, thread, thread_id).await,
        Ok(false) => Some(rest),
        Err(e) => {
            tracing::warn!(
                %thread_id,
                "could not check for open compaction child: {e}"
            );
            Some(rest)
        }
    }
}

enum IdleDecision {
    Continue,
    Exit,
    AwaitInput,
}

/// Perform the final idle check without yielding to the router task. Since the
/// router shares this `LocalSet`, an input either appears in `rx` here or is
/// sent after the receivers are dropped, causing the router to spawn a new
/// driver.
fn check_before_idle<C, S, H, O>(
    batch: &mut Vec<(InputMessage, String)>,
    inputs: &mut DriverInputs<O>,
    observer: &O,
    thread: &Thread<C, S, ChannelSender, H>,
    thread_id: &ThreadId<str>,
) -> IdleDecision
where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
    O: ThreadObserver,
{
    while let Ok((request, ack)) = inputs.subscribe_rx.try_recv() {
        deliver_subscription(observer, thread, thread_id, request, ack);
    }

    if let Ok(item) = inputs.rx.try_recv() {
        batch.push(item);
        while let Ok(item) = inputs.rx.try_recv() {
            batch.push(item);
        }
        IdleDecision::Continue
    } else if thread.awaiting_tool_result() {
        IdleDecision::AwaitInput
    } else {
        // Active subscriptions do not keep the driver resident. Their events
        // respawn it; embeddings can keep associated resources alive based on
        // subscription state when they observe this idle transition.
        IdleDecision::Exit
    }
}

/// Deliver one subscription request: hand it to the observer with a fresh
/// replay snapshot, then ack. Every arm that drains `subscribe_rx` goes
/// through here so the delivery contract lives in exactly one place.
fn deliver_subscription<C, S, H, O>(
    observer: &O,
    thread: &Thread<C, S, ChannelSender, H>,
    thread_id: &ThreadId<str>,
    request: O::SubscribeRequest,
    ack: oneshot::Sender<()>,
) where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
    O: ThreadObserver,
{
    observer.on_subscribe(thread_id, request, thread.replay_snapshot());
    let _ = ack.send(());
}

fn is_compaction_trigger(msg: &InputMessage) -> bool {
    msg.synthetic
        .as_ref()
        .is_some_and(SyntheticKind::is_compaction)
}

/// Split a batch into compaction reports and everything else, preserving
/// arrival order within each part. A report must be folded into history
/// before any other input is prepared against it, or a completion would
/// run on the pre-compaction history.
async fn split_compaction_reports<C, S, H>(
    thread: &Thread<C, S, ChannelSender, H>,
    thread_id: &ThreadId<str>,
    batch: Vec<(InputMessage, String)>,
) -> (Vec<(InputMessage, String)>, Vec<(InputMessage, String)>)
where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
{
    let mut reports = Vec::new();
    let mut rest = Vec::new();
    for item in batch {
        match thread.is_compaction_report(&item.0).await {
            Ok(true) => reports.push(item),
            Ok(false) => rest.push(item),
            Err(e) => {
                tracing::warn!(
                    %thread_id,
                    "could not check for a compaction report: {e}"
                );
                rest.push(item);
            }
        }
    }
    (reports, rest)
}

/// Hold a batch behind an open compaction child until its close report
/// arrives, then return reports first, followed by the held input and any
/// input that arrived after the report. Returns `None` if the input
/// channel closes (system shutting down).
async fn park_until_compaction_report<C, S, H, O>(
    mut parked: Vec<(InputMessage, String)>,
    inputs: &mut DriverInputs<O>,
    observer: &O,
    thread: &Thread<C, S, ChannelSender, H>,
    thread_id: &ThreadId<str>,
) -> Option<Vec<(InputMessage, String)>>
where
    C: ConversationStore + 'static,
    S: StateStore + 'static,
    H: HttpClient + 'static,
    O: ThreadObserver,
{
    loop {
        tokio::select! {
            biased;
            msg = inputs.rx.recv() => {
                let (msg, id) = msg?;
                match thread.is_compaction_report(&msg).await {
                    Ok(true) => {
                        let mut reports = vec![(msg, id)];
                        let mut tail = Vec::new();
                        while let Ok(item) = inputs.rx.try_recv() {
                            if matches!(thread.is_compaction_report(&item.0).await, Ok(true)) {
                                reports.push(item);
                            } else {
                                tail.push(item);
                            }
                        }
                        reports.extend(parked);
                        reports.extend(tail);
                        return Some(reports);
                    }
                    Ok(false) => parked.push((msg, id)),
                    Err(e) => {
                        tracing::warn!(
                            %thread_id,
                            "could not check for a compaction report while parked: {e}"
                        );
                        parked.push((msg, id));
                    }
                }
            }
            req = inputs.subscribe_rx.recv(), if !inputs.subscribe_closed => {
                match req {
                    Some((req, ack)) => {
                        deliver_subscription(observer, thread, thread_id, req, ack)
                    }
                    None => inputs.subscribe_closed = true,
                }
            }
        }
    }
}

fn handle_step_result(
    res: Result<StepOutcome, BoxError>,
    observer: &impl ThreadObserver,
    thread_id: &ThreadId<str>,
    total_tokens: &mut u64,
    compaction_triggered: &mut bool,
    is_compaction: bool,
    pending_batch: &mut Vec<(InputMessage, String)>,
) {
    match res {
        Ok(StepOutcome::Completed {
            usage,
            context_window,
        }) => {
            if let Some(u) = usage {
                // Use total_tokens which includes cached input. When prompt
                // caching is active, `input_tokens` alone undercounts usage.
                *total_tokens = u.total_tokens;
            }
            // Background compaction: trigger when the context is > 75% full.
            // Compaction threads are exempt: they inherit the parent's
            // history, so triggering on them only nests compaction children.
            if !is_compaction
                && !*compaction_triggered
                && context_window > 0
                && *total_tokens as usize > context_window * 3 / 4
            {
                *compaction_triggered = true;
                tracing::info!(
                    "Auto-compaction for thread {}: {} total tokens > 75% of {} context window",
                    thread_id,
                    total_tokens,
                    context_window
                );
                observer.on_event(
                    thread_id,
                    &AgentEvent::Info {
                        text: "✦ Auto-compaction triggered (context > 75%)".to_owned(),
                    },
                );
                pending_batch.push((
                    InputMessage {
                        content: InputMessageContent::User(UserContent::text("")),
                        group_id: thread_id.to_owned(),
                        metadata: None,
                        synthetic: Some(SyntheticKind::Tagged(TaggedSyntheticKind::Compaction)),
                        display_as: None,
                        subscription: false,
                    },
                    uuid::Uuid::new_v4().to_string(),
                ));
            }
        }
        Ok(StepOutcome::Skipped) => {}
        Err(e) => {
            observer.on_event(
                thread_id,
                &AgentEvent::Info {
                    text: format!("Error: {e}"),
                },
            );
        }
    }
}

struct DriverGuard {
    thread_id: ThreadId,
    active_threads: ActiveThreads,
    lifecycle_tx: mpsc::UnboundedSender<ThreadLifecycleEvent>,
}

impl Drop for DriverGuard {
    fn drop(&mut self) {
        self.active_threads
            .lock()
            .expect("bug: mutex poisoned")
            .remove(&self.thread_id);
        // Notify the embedding that this thread's driver exited, so it can
        // release per-conversation resources once nothing else is live.
        let _ = self.lifecycle_tx.send(ThreadLifecycleEvent {
            thread_id: self.thread_id.clone(),
            state: ThreadLifecycleState::Idle,
        });
    }
}
#[cfg(test)]
mod tests {
    use crate::system::events::AgentEvent;
    use crate::system::test_support::*;

    /// An active subscription does not keep a driver resident: once the
    /// subscription tool's result settles the call, the driver idles out, and a
    /// later subscription event respawns it.
    #[tokio::test(flavor = "current_thread")]
    async fn subscribed_thread_idles_and_event_respawns_it() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (mut running, mut rx, mut ctrl, _conv) =
                    start_system(vec![Box::new(SubscribeTool)], None);
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "subscribe")
                    .await;
                let _req = ctrl.next_request().await;
                ctrl.send_tool_call("tc-sub", "subscribe_tool", serde_json::json!({}));
                ctrl.finish();
                collect_until_finished(&mut rx).await;

                // The subscription result triggers one more round; after it the
                // thread holds an active subscription and nothing else.
                let _req2 = ctrl.next_request().await;
                ctrl.send_text("subscribed");
                ctrl.finish();
                collect_until_finished(&mut rx).await;

                wait_idle(&mut running).await;
                assert!(
                    running.is_idle(),
                    "an active subscription must not keep the driver resident"
                );

                // A subscription event arrives later: the router respawns a
                // driver and the event is processed in a child thread, which
                // reports a request to the model.
                running
                    .send(
                        subscription_event_input("t1", "tc-sub", "late event").0,
                        "ev-late",
                    )
                    .await;
                let child_req = ctrl.next_request().await;
                assert!(
                    tool_result_texts(&child_req)
                        .iter()
                        .any(|t| t.contains("late event")),
                    "the event must reach a respawned driver"
                );
                ctrl.send_text("handled");
                ctrl.finish();
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn auto_compaction_triggers_and_applies() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                // Tiny context window so the usage report crosses the threshold.
                let (mut running, mut rx, mut ctrl, _conv) =
                    start_system(vec![], Some(small_context_entry()));
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "hello")
                    .await;
                let _req = ctrl.next_request().await;
                ctrl.send_text("hi there");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;

                // The driver spawns a compaction child; close it with a summary.
                let creq = ctrl.next_request().await;
                assert!(is_compaction_req(&creq));
                handle_compaction_child(&mut ctrl, &creq, "summary of everything");

                // The parent eventually applies the compaction.
                loop {
                    if let Evt::E(AgentEvent::CompactionApplied) = next_evt(&mut rx).await {
                        break;
                    }
                }
                wait_idle(&mut running).await;
            })
            .await;
    }

    /// A compaction child inherits its parent's history, so its first
    /// completion already crosses the 75% threshold. It must not re-trigger
    /// compaction: no nested compaction child may spawn, and the same child
    /// must be able to take further turns and close.
    #[tokio::test(flavor = "current_thread")]
    async fn compaction_child_does_not_retrigger() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (mut running, mut rx, mut ctrl, _conv) =
                    start_system(vec![], Some(small_context_entry()));
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "hello")
                    .await;
                let _req = ctrl.next_request().await;
                ctrl.send_text("hi there");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;

                let creq = ctrl.next_request().await;
                assert!(is_compaction_req(&creq));
                let child_id = find_compaction_child_id(&creq);

                // High-usage text-only turn from the compaction child.
                ctrl.send_text("draft summary");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;
                wait_idle(&mut running).await;
                assert!(
                    ctrl.try_next_request().is_none(),
                    "compaction child must not spawn a nested compaction child"
                );

                // Waking the same child gives it another turn to close.
                running
                    .send_user_text(
                        rap_protocol::ThreadId::from_ref(child_id.as_str()),
                        "finish",
                    )
                    .await;
                let creq2 = ctrl.next_request().await;
                assert_eq!(
                    find_compaction_child_id(&creq2),
                    child_id,
                    "second request must belong to the original compaction child"
                );
                handle_compaction_child(&mut ctrl, &creq2, "summary of everything");

                loop {
                    if let Evt::E(AgentEvent::CompactionApplied) = next_evt(&mut rx).await {
                        break;
                    }
                }
                wait_idle(&mut running).await;
            })
            .await;
    }

    /// The parent driver idles out once the compaction spawn is handled.
    /// When it respawns (next user message) while the compaction child is
    /// still open, it must not re-trigger compaction and spawn a duplicate
    /// child: the latch is re-derived from the store on driver start. The
    /// respawned driver must also park behind the open child instead of
    /// running a completion on the still-uncompacted history, and the
    /// parked input must survive to run after the compaction lands.
    #[tokio::test(flavor = "current_thread")]
    async fn parent_respawn_does_not_duplicate_compaction_while_child_open() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (mut running, mut rx, mut ctrl, _conv) =
                    start_system(vec![], Some(small_context_entry()));
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "hello")
                    .await;
                let _req = ctrl.next_request().await;
                ctrl.send_text("hi there");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;

                let creq = ctrl.next_request().await;
                assert!(is_compaction_req(&creq));
                let child_id = find_compaction_child_id(&creq);

                // The child takes a turn and stays open. Both drivers idle
                // out, so the parent's next turn runs under a fresh driver.
                ctrl.send_text("draft summary");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;
                wait_idle(&mut running).await;

                // Respawn the parent while its history is still uncompacted.
                // The driver must stay resident, parked, and issue no
                // completion — and no duplicate compaction child.
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "more")
                    .await;
                let mut parked_seen = false;
                for _ in 0..20 {
                    assert!(
                        ctrl.try_next_request().is_none(),
                        "parked parent must not complete on uncompacted history"
                    );
                    if !running.is_idle() {
                        parked_seen = true;
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                }
                assert!(
                    parked_seen,
                    "parent driver should stay resident, parked behind the open compaction child"
                );
                for _ in 0..4 {
                    assert!(ctrl.try_next_request().is_none());
                    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                }

                // Waking the original child gives it a turn to close.
                running
                    .send_user_text(
                        rap_protocol::ThreadId::from_ref(child_id.as_str()),
                        "finish",
                    )
                    .await;
                let creq2 = ctrl.next_request().await;
                assert_eq!(find_compaction_child_id(&creq2), child_id);
                handle_compaction_child(&mut ctrl, &creq2, "summary of everything");
                loop {
                    if let Evt::E(AgentEvent::CompactionApplied) = next_evt(&mut rx).await {
                        break;
                    }
                }

                // The parked input now runs on the compacted history.
                let req = ctrl.next_request().await;
                assert!(!is_compaction_req(&req));
                let history = format!("{:?}", req.chat_history);
                assert!(
                    history.contains("more"),
                    "parked user input must survive compaction: {history}"
                );
                assert!(
                    history.contains("summary of everything"),
                    "post-compaction completion must see the summary: {history}"
                );
                // The summary heads the history, ahead of the parked input.
                let summary_at = history
                    .find("summary of everything")
                    .expect("summary present");
                let parked_at = history
                    .find("text: \"more\"")
                    .expect("parked input present");
                assert!(
                    summary_at < parked_at,
                    "summary must precede the parked input: {history}"
                );
                ctrl.send_text("resumed");
                ctrl.finish();
                collect_until_finished(&mut rx).await;
                wait_idle(&mut running).await;
            })
            .await;
    }

    /// The fail-open policy on `has_open_compaction_child`: when the store
    /// check errors, the respawned parent completes on its input instead of
    /// parking behind a compaction child it cannot verify. Pinning this
    /// keeps a future refactor from silently flipping an `Err` arm to
    /// fail-safe parking (which could strand input on a broken store).
    #[tokio::test(flavor = "current_thread")]
    async fn open_compaction_child_store_error_fails_open() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let (mut running, mut rx, mut ctrl, conv) = start_system_with_store(
                    FailingHasOpenStore::new(),
                    vec![],
                    Some(small_context_entry()),
                    true,
                );
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "hello")
                    .await;
                let _req = ctrl.next_request().await;
                ctrl.send_text("hi there");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;

                let creq = ctrl.next_request().await;
                assert!(is_compaction_req(&creq));

                // The child takes a turn and stays open; both drivers idle.
                ctrl.send_text("draft summary");
                ctrl.finish_with_usage(high_usage());
                collect_until_finished(&mut rx).await;
                wait_idle(&mut running).await;

                // Arm the store failure, then respawn the parent: both the
                // latch seed and the park check now error, and the parent
                // must still complete rather than park forever.
                conv.set_fail(true);
                running
                    .send_user_text(rap_protocol::ThreadId::from_ref("t1"), "more")
                    .await;
                let req =
                    tokio::time::timeout(std::time::Duration::from_secs(5), ctrl.next_request())
                        .await
                        .expect("fail-open: parent must complete, not park on a store error");
                assert!(!is_compaction_req(&req));
                let history = format!("{:?}", req.chat_history);
                assert!(
                    history.contains("more"),
                    "input must proceed unparked: {history}"
                );
                ctrl.send_text("resumed");
                ctrl.finish();
                collect_until_finished(&mut rx).await;
                wait_idle(&mut running).await;
            })
            .await;
    }
}
