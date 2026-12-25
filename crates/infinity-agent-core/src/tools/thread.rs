use async_trait::async_trait;
use infinity_provider_protocol::message::{Text, ToolResult, ToolResultContent, UserContent};
use rap_protocol::ThreadId;
use tracing;

use super::{Tool, ToolContext, send_tool_error};
use crate::message::{
    InfinityMessage, InputMessage, InputMessageContent, SyntheticKind, TaggedSyntheticKind,
};
use crate::traits::{ConversationStore, InputSender, SpawnContext};
use rap_client::http::HttpClient;
use rap_client::notifier::RapNotifier;

/// Maximum number of threads allowed in one stack (root → … → leaf).
///
/// Enforced by `spawn_thread` (via [`may_spawn`]) before any store write:
/// the cap binds the parent, so a tree never exceeds this depth and
/// recursive self-delegation dies at a fixed bound instead of growing
/// without limit. Raise the constant here — the single enforcement point —
/// to widen it.
const MAX_THREAD_DEPTH: usize = 8;

/// Whether a thread whose stack is `stack` may spawn another thread. The
/// child's stack would be one longer, so the cap binds at `MAX_THREAD_DEPTH`
/// entries: a thread already at the maximum is excluded.
fn may_spawn(stack: &[ThreadId]) -> bool {
    stack.len() < MAX_THREAD_DEPTH
}

/// Normalize the raw `child_of` argument into a thread stack.
///
/// Models occasionally drop the array wrapper and send the bare ID string;
/// that shape normalizes into a one-element path so validation compares real
/// identities. Absence and an explicit null both mean "declared no ancestry":
/// an empty chain, which the caller-side comparison then rejects honestly.
fn parse_child_of(raw: Option<&serde_json::Value>) -> Result<Vec<ThreadId>, String> {
    match raw {
        None | Some(serde_json::Value::Null) => Ok(Vec::new()),
        Some(serde_json::Value::String(s)) => Ok(vec![ThreadId::from(s.as_str())]),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .map(|item| match item.as_str() {
                Some(s) => Ok(ThreadId::from(s)),
                None => Err(format!("child_of entries must be strings, got {item}")),
            })
            .collect(),
        Some(other) => Err(format!(
            "child_of must be an array of thread ID strings, got {other}"
        )),
    }
}

/// Tool that spawns a new child thread and returns its ID.
pub struct SpawnThreadTool<C: ConversationStore> {
    pub conversation_store: C,
}

#[async_trait]
impl<M: InputSender + 'static, C: ConversationStore + 'static> Tool<M> for SpawnThreadTool<C> {
    fn name(&self) -> &str {
        "spawn_thread"
    }

    fn description(&self) -> &str {
        "Spawn a new child thread for a sub-task. By default the new thread inherits the conversation context of the current thread and will see its tasks automatically. Pass fresh_context: true to spawn a subagent WITHOUT the inherited context. Returns the new thread ID."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "instructions": {
                    "type": "string",
                    "description": "Instructions for the spawned thread describing what it should do. Make sure to include in the instructions what **you plan to do while the thread runs** to make sure the child thread doesn't accidentally duplicate your work."
                },
                "child_of": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "The thread stack that you are spawning from, used for validation. Pass the full thread stack from root to current thread. For example, if you are the root thread 'R', pass [\"R\"]. If you are child 'A' of root 'R', pass [\"R\", \"A\"]."
                },
                "fresh_context": {
                    "type": "boolean",
                    "description": "If true, the child thread starts with a FRESH (empty) context: it does NOT inherit the conversation history of this thread or its ancestors. Use this for independent sub-tasks where the accumulated context would be irrelevant or distracting. The instructions must then be fully self-contained: include all relevant file paths, IDs, requirements, and background the child needs. Defaults to false (full context inheritance)."
                }
            },
            "required": ["instructions", "child_of"]
        })
    }

    async fn execute(
        &self,
        _args: serde_json::Value,
        _id: rap_protocol::ToolCallId,
        _call_id: Option<rap_protocol::ProviderCallId>,
        _context: &ToolContext<M>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }

    fn supports_sync(&self) -> bool {
        true
    }

    async fn execute_synchronous(
        &self,
        args: &serde_json::Value,
        id: &rap_protocol::ToolCallId<str>,
        call_id: Option<&rap_protocol::ProviderCallId<str>>,
        context: &ToolContext<M>,
    ) -> Option<ToolResult> {
        let error_result = |text: String| -> Option<ToolResult> {
            Some(ToolResult {
                id: id.as_str().to_owned(),
                call_id: call_id.map(|c| c.as_str().to_owned()),
                content: vec![ToolResultContent::Text(Text { text })],
            })
        };

        // Depth cap before anything else: it is a property of the caller's
        // situation rather than of the arguments, and it is terminal — no
        // corrected argument can lift it, so checking first keeps every
        // message from inviting a retry that could never succeed.
        if !may_spawn(&context.thread_stack) {
            return error_result(format!(
                "Error: your thread stack is already {} deep, at the maximum of {}. Threads cannot nest deeper: complete your assigned task directly in this thread, and use report_to_parent to send results upward.",
                context.thread_stack.len(),
                MAX_THREAD_DEPTH
            ));
        }

        // Normalize the declared ancestry, then validate it against the
        // runtime's own record: a bare-string emission becomes a one-element
        // path instead of being silently coerced into an empty chain that
        // mismatches every real thread.
        let child_of = match parse_child_of(args.get("child_of")) {
            Ok(ids) => ids,
            Err(reason) => {
                return error_result(format!(
                    "Error: malformed child_of argument: {reason}. It must be a JSON array of thread ID strings naming your stack from the root down to this thread. You are in thread {}; retry with the corrected argument.",
                    context.group_id
                ));
            }
        };

        if child_of != context.thread_stack {
            return error_result(format!(
                "Error: child_of {:?} does not match your actual thread stack {:?}. You are in thread {}. To spawn a child, retry with child_of set to your actual stack: a JSON array of thread ID strings, from the root down to and including this thread.",
                child_of, context.thread_stack, context.group_id
            ));
        }

        let fresh_context = args
            .get("fresh_context")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        // Spawn the child right *before* the spawn call and give the child
        // its own copy of the call (seeded below), instead of letting the
        // child see the parent's copy through its inherited slice. The child
        // then owns the call its seed instructions (and later parent
        // messages) resolve against, even after the parent's copy — or the
        // child's inherited prefix — is folded into a compaction summary.
        let spawn_context = if fresh_context {
            SpawnContext::Fresh
        } else {
            // spawn_thread only executes synchronously, and the runtime
            // always provides the safe spawn point on that path.
            SpawnContext::InheritUpTo(context.safe_spawn_point.expect(
                "bug: spawn_thread executed without a safe spawn point in the tool context",
            ))
        };

        let new_thread_id = match self
            .conversation_store
            .spawn_thread(&context.group_id, id, false, spawn_context)
            .await
        {
            Ok(id) => id,
            Err(e) => {
                tracing::error!("failed to spawn thread in conversation store: {e}");
                return error_result(format!("Error: failed to spawn thread: {e}"));
            }
        };

        tracing::info!(
            "Spawned new thread {} from parent {} (fresh_context: {})",
            new_thread_id,
            context.group_id,
            fresh_context
        );

        let instructions = args
            .get("instructions")
            .expect("bug: missing 'instructions' arg")
            .as_str()
            .expect("bug: 'instructions' arg is not a string");

        // Write the child's own copy of the spawn call into its (so far
        // empty) store, pairing with the instruction tool result sent below.
        // Fresh threads need it because they inherit nothing; inherit
        // threads because their cutoff excludes the parent's copy (see
        // `spawn_context` above). The call is duplicated verbatim — same
        // provider call_id and arguments — so the child's model-facing
        // history is exactly what the provider originally emitted.
        let spawn_tool_call = InfinityMessage::ToolCall {
            call: infinity_provider_protocol::message::ToolCall {
                id: id.as_str().to_owned(),
                call_id: call_id.map(|c| c.as_str().to_owned()),
                function: infinity_provider_protocol::message::ToolFunction {
                    name: "spawn_thread".to_owned(),
                    arguments: args.clone(),
                },
            },
            display_as: None,
        };
        // A fresh-context child's view excludes the parent's system prompt
        // record, so seed it ahead of the spawn call: the tree keeps one
        // frozen prompt, and the call stays the child's `history.last()`.
        let mut seed = Vec::new();
        if fresh_context {
            seed.push((
                InfinityMessage::SystemPrompt {
                    text: context.system_prompt.clone(),
                },
                None,
            ));
        }
        seed.push((spawn_tool_call, None));
        if let Err(e) = self
            .conversation_store
            .append_messages(&new_thread_id, seed)
            .await
        {
            tracing::error!("failed to seed child thread with spawn call: {e}");
            return error_result(format!("Error: failed to seed child thread: {e}"));
        }

        // The system prompt carries no thread IDs (it must be identical for
        // every thread in a tree), so tell the child its full stack here.
        let child_stack = context
            .thread_stack
            .iter()
            .chain(std::iter::once(&new_thread_id))
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(", ");
        // Identity and task only: the parent–child reporting protocol is
        // defined once in the system prompt (`default_prompt.md`).
        let child_instructions = if fresh_context {
            format!(
                "You are now INSIDE a newly created thread with a FRESH context. Your thread ID is {} and your thread stack is [{}]. You do NOT inherit any conversation history from your parent thread, so do not assume any other background. Your task is to exactly follow these instructions: {}\n. Start by repeating to yourself the instructions, then begin.",
                new_thread_id, child_stack, instructions
            )
        } else {
            format!(
                "You are now INSIDE the thread that you requested to create. Your thread ID is {} and your thread stack is [{}]. Your next task is to exactly follow these instructions: {}\n. Start by repeating to yourself the instructions, ignoring thinking from the parent context. Make sure to not be confused by the parent context. If the parent was planning to spawn more threads, you should not.",
                new_thread_id, child_stack, instructions
            )
        };

        let child_result = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: id.as_str().to_owned(),
                // Must match the seeded call's call_id (preserved above).
                call_id: call_id.map(|c| c.as_str().to_owned()),
                content: vec![ToolResultContent::Text(Text {
                    text: child_instructions,
                })],
            })),
            group_id: new_thread_id.clone(),
            metadata: None,
            synthetic: None,
            display_as: None,
            subscription: false,
        };

        context
            .message_sender
            .send_to_input_queue(child_result, id.as_str())
            .await
            .expect("failed to send child thread message to input queue");

        Some(ToolResult {
            id: id.as_str().to_owned(),
            call_id: call_id.map(|c| c.as_str().to_owned()),
            content: vec![ToolResultContent::Text(Text {
                text: format!(
                    "Child thread is successfully spawned and has ID: {}. You will be notified automatically when the child has anything to report. Make sure that you **do not** do the task assigned to the child thread.",
                    new_thread_id
                ),
            })],
        })
    }
}

/// Tool that sends a report to the parent thread without closing the current thread.
pub struct ReportToParentTool<C: ConversationStore> {
    pub conversation_store: C,
}

#[async_trait]
impl<M: InputSender + 'static, C: ConversationStore + 'static> Tool<M> for ReportToParentTool<C> {
    fn name(&self) -> &str {
        "report_to_parent"
    }

    fn description(&self) -> &str {
        "Send a report to the parent thread. Use this when you have intermediate results, updates, or information the parent should know about while you continue working."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "report": {
                    "type": "string",
                    "description": "The report content to send to the parent thread."
                }
            },
            "required": ["report"]
        })
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        id: rap_protocol::ToolCallId,
        call_id: Option<rap_protocol::ProviderCallId>,
        context: &ToolContext<M>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Some(report_text) = args["report"].as_str() else {
            return send_tool_error(context, &id, call_id, "report is required").await;
        };

        let Some((parent_id, spawn_tool_call_id)) = self
            .conversation_store
            .get_thread_parent_info(&context.group_id)
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
        else {
            return send_tool_error(
                context,
                &id,
                call_id,
                "No parent thread found — this is a root thread",
            )
            .await;
        };

        let is_subscription = self
            .conversation_store
            .is_subscription_event_thread(&context.group_id)
            .await
            .unwrap_or(false);

        tracing::info!(
            "Sending report from thread {} to parent {} via tool call {}",
            context.group_id,
            parent_id,
            spawn_tool_call_id
        );

        let formatted_report = if is_subscription {
            format!(
                "Report from temporary child thread created to process a subscription event:\n{}",
                report_text
            )
        } else {
            format!("Report from child thread: {}", report_text)
        };

        let report_message = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: String::new(),
                call_id: None,
                content: vec![ToolResultContent::Text(Text {
                    text: formatted_report,
                })],
            })),
            group_id: parent_id,
            metadata: None,
            synthetic: Some(SyntheticKind::Tagged(TaggedSyntheticKind::ThreadReport {
                tool_call_id: spawn_tool_call_id,
                child_thread_id: context.group_id.clone(),
                closed: false,
            })),
            display_as: None,
            subscription: false,
        };

        context
            .message_sender
            .send_to_input_queue(report_message, id.as_str())
            .await?;

        let tool_result = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: id.clone().into_inner(),
                call_id: call_id.map(|c| c.into_inner()),
                content: vec![ToolResultContent::Text(Text {
                    text: "Report sent to parent thread.".to_owned(),
                })],
            })),
            group_id: context.group_id.clone(),
            metadata: None,
            synthetic: None,
            display_as: None,
            subscription: false,
        };

        context
            .message_sender
            .send_to_input_queue(tool_result, id.as_str())
            .await?;

        Ok(())
    }
}

/// Tool that closes a thread, returning control to the parent.
pub struct CloseThreadTool<C: ConversationStore, H: HttpClient> {
    pub conversation_store: C,
    /// Optional notifier that informs RAP tool servers about the thread closure.
    /// Best-effort: failures are logged but do not prevent the thread from closing.
    pub rap_notifier: Option<RapNotifier<H>>,
}

#[async_trait]
impl<M: InputSender + 'static, C: ConversationStore + 'static, H: HttpClient + 'static> Tool<M>
    for CloseThreadTool<C, H>
{
    fn name(&self) -> &str {
        "close_thread"
    }

    fn description(&self) -> &str {
        "Permanently shuts down the specified thread, marking it as complete. Use this from a thread that wants to close itself. Make sure to cancel any subscriptions you created before calling this. If the thread has additional information has not already been reported to the parent, include it in report_to_parent. Omit report_to_parent if there is nothing worth reporting."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "thread_id": {
                    "type": "string",
                    "description": "The ID of the thread to close."
                },
                "report_to_parent": {
                    "type": "string",
                    "description": "Optional report to send to the parent thread."
                }
            },
            "required": ["thread_id"]
        })
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        id: rap_protocol::ToolCallId,
        call_id: Option<rap_protocol::ProviderCallId>,
        context: &ToolContext<M>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Some(thread_id) = args["thread_id"].as_str() else {
            return send_tool_error(context, &id, call_id, "thread_id is required").await;
        };
        let thread_id = ThreadId::from(thread_id);

        if thread_id != context.group_id {
            return send_tool_error(
                context,
                &id,
                call_id,
                format!(
                    "the provided thread ID to close {} does not match the current thread ID {}",
                    thread_id, context.group_id
                ),
            )
            .await;
        }

        // Prevent closing the root thread
        let Some((parent_id, spawn_tool_call_id)) = self
            .conversation_store
            .get_thread_parent_info(&thread_id)
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
        else {
            return send_tool_error(
                context,
                &id,
                call_id,
                "cannot close the root thread. Only child threads can be closed.",
            )
            .await;
        };

        let report = args.get("report_to_parent").and_then(|v| v.as_str());

        self.conversation_store
            .close_thread(&thread_id)
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?;

        tracing::info!("Closed thread {}", thread_id);

        // Every child reports the same way: the raw report (no content if
        // none). The parent decides what it means — a compaction thread's
        // report is its summary, which the parent applies and records; other
        // reports are worded and folded into its history (see
        // `prepare_input`).
        tracing::info!(
            "Sending report from thread {} to parent {} via tool call {}",
            thread_id,
            parent_id,
            spawn_tool_call_id
        );
        let report_message = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: String::new(),
                call_id: None,
                content: report
                    .map(|text| {
                        ToolResultContent::Text(Text {
                            text: text.to_owned(),
                        })
                    })
                    .into_iter()
                    .collect(),
            })),
            group_id: parent_id,
            metadata: None,
            synthetic: Some(SyntheticKind::Tagged(TaggedSyntheticKind::ThreadReport {
                tool_call_id: spawn_tool_call_id,
                child_thread_id: thread_id.clone(),
                closed: true,
            })),
            display_as: None,
            subscription: false,
        };
        context
            .message_sender
            .send_to_input_queue(report_message, id.as_str())
            .await?;

        // Best-effort: notify RAP tool servers that this thread has been closed
        // so they can clean up thread-specific resources (e.g. sandboxes).
        if let Some(ref notifier) = self.rap_notifier {
            notifier.notify_thread_closed(&thread_id).await;
        }

        Ok(())
    }
}

/// Tool that sends a message to a child thread, injected inline into its history.
pub struct SendMessageToChildTool<C: ConversationStore> {
    pub conversation_store: C,
}

#[async_trait]
impl<M: InputSender + 'static, C: ConversationStore + 'static> Tool<M>
    for SendMessageToChildTool<C>
{
    fn name(&self) -> &str {
        "send_message_to_child"
    }

    fn description(&self) -> &str {
        "Send a message to a child thread. The message will be injected inline into the child's conversation history."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "thread_id": {
                    "type": "string",
                    "description": "The ID of the child thread to send the message to."
                },
                "message": {
                    "type": "string",
                    "description": "The message content to send to the child thread."
                }
            },
            "required": ["thread_id", "message"]
        })
    }

    async fn execute(
        &self,
        args: serde_json::Value,
        id: rap_protocol::ToolCallId,
        call_id: Option<rap_protocol::ProviderCallId>,
        context: &ToolContext<M>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let Some(child_thread_id) = args["thread_id"].as_str().map(ThreadId::from) else {
            return send_tool_error(context, &id, call_id, "thread_id is required").await;
        };
        let Some(message_text) = args["message"].as_str() else {
            return send_tool_error(context, &id, call_id, "message is required").await;
        };

        let Some((parent_id, spawn_tool_call_id)) = self
            .conversation_store
            .get_thread_parent_info(&child_thread_id)
            .await
            .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
        else {
            return send_tool_error(
                context,
                &id,
                call_id,
                "Child thread not found or has no parent",
            )
            .await;
        };

        if parent_id != context.group_id {
            return send_tool_error(
                context,
                &id,
                call_id,
                format!(
                    "thread {} is not a child of the current thread {}",
                    child_thread_id, context.group_id
                ),
            )
            .await;
        }

        tracing::info!(
            "Sending message from parent {} to child thread {} via tool call {}",
            context.group_id,
            child_thread_id,
            spawn_tool_call_id
        );

        let child_message = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: String::new(),
                call_id: None,
                content: vec![ToolResultContent::Text(Text {
                    text: format!("Message from parent thread: {}", message_text),
                })],
            })),
            group_id: child_thread_id.clone(),
            metadata: None,
            synthetic: Some(SyntheticKind::Tagged(TaggedSyntheticKind::ParentMessage {
                tool_call_id: spawn_tool_call_id,
            })),
            display_as: None,
            subscription: false,
        };

        context
            .message_sender
            .send_to_input_queue(child_message, id.as_str())
            .await?;

        let tool_result = InputMessage {
            content: InputMessageContent::User(UserContent::ToolResult(ToolResult {
                id: id.clone().into_inner(),
                call_id: call_id.map(|c| c.into_inner()),
                content: vec![ToolResultContent::Text(Text {
                    text: "Message sent to child thread.".to_owned(),
                })],
            })),
            group_id: context.group_id.clone(),
            metadata: None,
            synthetic: None,
            display_as: None,
            subscription: false,
        };

        context
            .message_sender
            .send_to_input_queue(tool_result, id.as_str())
            .await?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use rap_protocol::{ThreadId, ToolCallId};

    use super::{MAX_THREAD_DEPTH, SpawnThreadTool, may_spawn, parse_child_of};
    use crate::stores::InMemoryConversationStore;
    use crate::tools::{Tool, ToolContext};
    use crate::traits::{ConversationStore, InputSender};

    /// No-op input sender: the depth-cap rejections under test return
    /// before any message is enqueued.
    #[derive(Clone)]
    struct StubSender;

    #[async_trait]
    impl InputSender for StubSender {
        type Error = std::io::Error;

        async fn send_to_input_queue(
            &self,
            _message: crate::message::InputMessage,
            _dedup_id: &str,
        ) -> Result<(), std::io::Error> {
            Ok(())
        }
    }

    fn max_depth_context() -> (ToolContext<StubSender>, Vec<String>) {
        let ids: Vec<String> = (0..MAX_THREAD_DEPTH).map(|i| format!("t{i}")).collect();
        let context = ToolContext {
            message_sender: StubSender,
            group_id: ThreadId::from(ids.last().expect("stack is non-empty").as_str()),
            callback_url: String::new(),
            user_id: None,
            thread_stack: ids.iter().map(|id| ThreadId::from(id.as_str())).collect(),
            safe_spawn_point: None,
            system_prompt: String::new(),
        };
        (context, ids)
    }

    fn result_text(result: Option<infinity_provider_protocol::message::ToolResult>) -> String {
        let result = result.expect("a rejection returns a tool result");
        match &result.content[..] {
            [infinity_provider_protocol::message::ToolResultContent::Text(t)] => t.text.clone(),
            other => panic!("expected a single text result, got {other:?}"),
        }
    }

    /// A model's occasional mistake — dropping the array wrapper and sending
    /// the bare ID string — normalizes into a one-element path so validation
    /// compares real identities instead of blaming identity confusion.
    #[test]
    fn bare_string_child_of_normalizes_to_a_one_element_path() {
        let parsed = parse_child_of(Some(&serde_json::json!("root")))
            .expect("a bare ID string must normalize");
        assert_eq!(parsed, vec![ThreadId::from("root")]);
    }

    /// The canonical shape parses positionally: the anti-confusion guard
    /// compares chains element by element, so order must survive unchanged.
    #[test]
    fn canonical_array_form_parses_positionally() {
        let parsed =
            parse_child_of(Some(&serde_json::json!(["r", "a"]))).expect("an array must parse");
        assert_eq!(parsed, vec![ThreadId::from("r"), ThreadId::from("a")]);
    }

    /// Absence and an explicit null both mean "declared no ancestry": an
    /// empty chain, which the caller-side comparison then rejects honestly.
    #[test]
    fn missing_or_null_child_of_is_an_empty_chain() {
        assert!(parse_child_of(None).expect("absence parses").is_empty());
        assert!(
            parse_child_of(Some(&serde_json::Value::Null))
                .expect("null parses")
                .is_empty()
        );
    }

    /// Bad entries and bad top-level shapes are rejected verbatim, never
    /// silently coerced into an empty chain that blames identity confusion.
    #[test]
    fn malformed_child_of_is_rejected_verbatim() {
        let bad_entry =
            parse_child_of(Some(&serde_json::json!(["ok", 7]))).expect_err("numeric entry fails");
        assert!(
            bad_entry.contains("7"),
            "the error must echo the offending entry verbatim: {bad_entry}"
        );
        let bad_shape = parse_child_of(Some(&serde_json::json!({ "r": "a" })))
            .expect_err("an object shape fails");
        assert!(
            bad_shape.contains("array"),
            "the error must name the required shape: {bad_shape}"
        );
    }

    /// An empty declared chain can never match a real thread: every live
    /// thread sits at depth ≥ 1, so the caller-side comparison rejects it.
    #[test]
    fn empty_declared_chain_matches_no_real_thread() {
        let declared = parse_child_of(None).expect("absence parses");
        let actual: Vec<ThreadId> = vec![ThreadId::from("root")];
        assert_ne!(declared, actual);
    }

    /// The depth cap pins its own boundary: one entry short of the maximum
    /// may still spawn; at the maximum the chain is closed, and no argument
    /// shape can reopen it — the rejection routes the model back to its
    /// assigned task instead of blaming it for the platform's limit.
    #[test]
    fn depth_cap_binds_at_the_maximum() {
        let stack = |len: usize| {
            (0..len)
                .map(|i| ThreadId::from(format!("t{i}")))
                .collect::<Vec<_>>()
        };
        assert!(may_spawn(&stack(MAX_THREAD_DEPTH - 1)));
        assert!(!may_spawn(&stack(MAX_THREAD_DEPTH)));
        assert!(!may_spawn(&stack(MAX_THREAD_DEPTH + 1)));
    }

    /// The cap is enforced at the entrypoint, not only in the helper: a
    /// caller already at the maximum is rejected with the terminal message
    /// and no child is written to the store.
    #[tokio::test]
    async fn execute_synchronous_rejects_spawn_at_max_depth() {
        let store = InMemoryConversationStore::new();
        let (context, ids) = max_depth_context();
        store
            .ensure_root_thread(&ThreadId::from(ids[0].as_str()))
            .await
            .expect("root");
        let tool = SpawnThreadTool {
            conversation_store: store.clone(),
        };
        let args = serde_json::json!({
            "instructions": "do it",
            "child_of": ids,
            "fresh_context": true,
        });
        let text = result_text(
            tool.execute_synchronous(&args, ToolCallId::from_ref("tc-1"), None, &context)
                .await,
        );
        assert!(
            text.contains(&format!("at the maximum of {MAX_THREAD_DEPTH}")),
            "cap error names the maximum: {text}"
        );
        assert!(
            text.contains("complete your assigned task directly"),
            "cap error routes back to the task: {text}"
        );
        let (history, _, _) = store
            .load_history_with_ancestors(&ThreadId::from(ids[0].as_str()))
            .await
            .expect("load root history");
        assert!(history.is_empty(), "no child write reached the store");
    }

    /// Depth binds before argument validation: an over-depth caller with
    /// malformed arguments still gets the terminal cap error, never a
    /// corrected-argument invitation that could never succeed.
    #[tokio::test]
    async fn depth_cap_precedes_child_of_validation() {
        let store = InMemoryConversationStore::new();
        let (context, _ids) = max_depth_context();
        let tool = SpawnThreadTool {
            conversation_store: store,
        };
        let args = serde_json::json!({
            "instructions": "do it",
            "child_of": 7,
        });
        let text = result_text(
            tool.execute_synchronous(&args, ToolCallId::from_ref("tc-1"), None, &context)
                .await,
        );
        assert!(
            text.contains(&format!("at the maximum of {MAX_THREAD_DEPTH}")),
            "cap error wins over malformed arguments: {text}"
        );
        assert!(!text.contains("malformed"), "no retry invitation: {text}");
    }
}
