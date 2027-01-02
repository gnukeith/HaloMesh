
#[cfg(test)]
mod f4_transcript_resume_contract {
    //! F4 (correctness lane): one offline contract test for a tool turn and its
    //! resumed turn, driven only through supported control-plane paths.
    //!
    //! Bound to reference-v8/control-plane at the checksums recorded in
    //! work/mf4/manifest.sha256. No engine, no device, no network, no listener,
    //! no model or published tokenizer asset: the tokenizer is a synthetic
    //! WordLevel fixture written into TMPDIR (the same construction the crate's
    //! own http.rs tests already use) and the backend is crate::ffi::MockBackend.
    //!
    //! The test never approves a tool call and never disables Tool Armor. The
    //! enforced path always computes halomesh_core::armor_decision and requires
    //! 2; the only permissive guard double exists to prove that a malformed
    //! authority still fails closed without consulting a worker.

    use super::*;
    use crate::ffi::{ARMOR_FAIL_UNAVAILABLE, MockBackend, UnavailableAudio};
    use crate::prefix::{MemoryBudget, PAGE_TOKENS};
    use crate::scheduler::SchedulerConfig;
    use crate::wire::DSML;

    const MODEL: &str = "halomesh-model";
    const SESSION_ID: &str = "0123456789abcdef0123456789abcdef";
    const TOKENIZER_FIXTURE: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"alpha":1,"beta":2,"gamma":3,"delta":4,"please":5,"read":6,"the":7,"file":8,"RESULT_A":9,"RESULT_B":10,"RESULT_D":11,"calls":12,"invoke":13,"parameter":14,"name":15,"string":16,"true":17,"false":18},"unk_token":"<unk>"}}"#;

    fn long_user_text() -> String {
        let mut text = String::from("please read the file");
        for index in 0..300 {
            text.push_str(&format!(" w{index}"));
        }
        text
    }

    fn tools_json() -> Value {
        json!([
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "list", "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}}}}
        ])
    }

    /// One complete DSML tool call, in the exact shape the OutputParser accepts.
    fn dsml_output() -> String {
        format!(
            "\n\n<{DSML} calls>\n<{DSML} invoke name=\"read\">\n<{DSML} parameter name=\"path\" string=\"true\">/etc/hosts</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"
        )
    }

    fn tool_call_json(call: &ParsedToolCall) -> Value {
        json!({
            "id": call.id.clone(),
            "type": "function",
            "function": {"name": call.name.clone(), "arguments": call.arguments.clone()},
        })
    }

    /// Stand-in for the CPU decision model. deny = true reproduces the observed
    /// behaviour (the CPU guard denied 3 of 3); deny = false is used only by the
    /// fail-closed control and must never be consulted.
    #[derive(Default)]
    struct DecisionModelStub {
        deny: bool,
        consulted: AtomicU64,
        allowed: AtomicU64,
    }

    impl DecisionModelStub {
        fn denying() -> Self {
            Self {
                deny: true,
                ..Self::default()
            }
        }

        fn permissive() -> Self {
            Self {
                deny: false,
                ..Self::default()
            }
        }

        fn consulted(&self) -> u64 {
            self.consulted.load(Ordering::Acquire)
        }

        fn allowed(&self) -> u64 {
            self.allowed.load(Ordering::Acquire)
        }
    }

    impl ArmorGuard for DecisionModelStub {
        fn preflight_tool_calls(
            &self,
            _job: &ArmorJob,
            _cancel: &ArmorCancel,
        ) -> Result<(), ArmorError> {
            Ok(())
        }

        fn inspect_tool_calls(&self, _job: &ArmorJob) -> Result<ArmorVerdict, ArmorError> {
            self.consulted.fetch_add(1, Ordering::AcqRel);
            if self.deny {
                Ok(ArmorVerdict::SoftDeny(
                    "cpu decision model denied".to_owned(),
                ))
            } else {
                self.allowed.fetch_add(1, Ordering::AcqRel);
                Ok(ArmorVerdict::Allow)
            }
        }

        fn inspect_tool_calls_cancellable(
            &self,
            job: &ArmorJob,
            _deadline: Instant,
            _cancel: &ArmorCancel,
        ) -> Result<ArmorVerdict, ArmorError> {
            self.inspect_tool_calls(job)
        }
    }

    #[tokio::test]
    async fn f4_transcript_resume_contract() {
        let dir = std::env::temp_dir().join(format!("hm-f4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        let tok_path = dir.join("tok.json");
        std::fs::write(&tok_path, TOKENIZER_FIXTURE).expect("write tokenizer fixture");
        let tokenizer =
            Arc::new(HfTokenizer::from_file(&tok_path).expect("parse tokenizer fixture"));

        let keys = Arc::new(
            KeyStore::open(dir.join("keys.db"), dir.join("pepper.bin"), None).expect("key store"),
        );
        let created = keys.add_key(None, true, false).expect("add key");
        let auth = keys.verify(&created.raw_key).expect("verify key");
        assert!(auth.armor_default, "key default must keep Tool Armor on");
        let owner = auth.user_id;

        let budget = Arc::new(Mutex::new(
            MemoryBudget::new(64 * 1024 * 1024, 2_000_000, 1_000_000).expect("budget"),
        ));
        let dsml = dsml_output();
        let backend = Arc::new(MockBackend::with_reply(dsml.clone()));
        let scheduler = Arc::new(Scheduler::new(
            keys.clone(),
            budget.clone(),
            backend.clone(),
            SchedulerConfig {
                tokenizer_fingerprint: tokenizer.hash(),
                ..SchedulerConfig::default()
            },
        ));
        let guard = Arc::new(DecisionModelStub::denying());
        let state = AppState {
            keys: keys.clone(),
            cache: Arc::new(Mutex::new(PrefixCache::new(budget.clone()))),
            coalescer: Arc::new(PrefixCoalescer::new()),
            scheduler: scheduler.clone(),
            armor: guard.clone(),
            audio: Arc::new(UnavailableAudio),
            metrics: Arc::new(Metrics::new()),
            tokenizer: tokenizer.clone(),
            config: AppConfig::default(),
        };
        let model_id = model_key(&state.config.served_model);
        let tok_hash = tokenizer.hash();

        // ---- 1. supported message parsing and prompt construction (turn 1) ----
        let body1 = serde_json::to_string(&json!({
            "model": MODEL,
            "stream": false,
            "messages": [{"role": "user", "content": long_user_text()}],
            "tools": tools_json(),
        }))
        .expect("body1");
        let request1: ChatRequest = serde_json::from_str(&body1).expect("parse request1");
        let max_tokens = resolve_max_tokens(
            &request1,
            state.config.default_max_tokens,
            state.config.max_tokens_limit,
        )
        .expect("max tokens");
        let sampling = resolve_sampling(&request1).expect("sampling");
        let (thinking, _budget) = resolve_format_options(&request1).expect("format options");
        validate_tool_choice(&request1, thinking).expect("tool choice");
        // thinking = false keeps the assistant transition deterministic so the
        // resumed transcript can be compared byte for byte.
        let plan1 = build_prompt(&state.tokenizer, &request1, false).expect("prompt plan 1");

        assert!(plan1.canonical.starts_with("<｜begin▁of▁sentence｜>"));
        assert!(plan1.canonical.contains("<｜User｜>"));
        assert!(
            plan1.canonical.ends_with("<｜Assistant｜>"),
            "turn 1 must stop at the assistant transition"
        );
        assert_eq!(
            plan1.tokens,
            state
                .tokenizer
                .encode(&plan1.canonical)
                .expect("encode canonical"),
            "prompt tokens must equal a plain encode of the canonical transcript"
        );
        assert!(
            plan1.tokens.len() >= 2 * PAGE_TOKENS,
            "fixture must span at least two prefix pages, got {}",
            plan1.tokens.len()
        );
        assert!(
            plan1.armor_authority.is_ok(),
            "a plain user turn must build a trusted authority"
        );
        let authority1 = plan1
            .armor_authority
            .as_ref()
            .expect("authority")
            .as_str()
            .to_owned();
        assert!(authority1.starts_with("[authority]\ncurrent: "));
        assert!(
            !authority1.contains("tool_result"),
            "untrusted tool text must never enter the authority"
        );
        assert!(
            plan1.prefix_boundaries.iter().all(|page| *page > 0
                && (*page as usize) % PAGE_TOKENS == 0
                && (*page as usize) < plan1.tokens.len()),
            "prefix boundaries must be verified whole pages inside the prompt"
        );

        // ---- 2. guard policy is computed, never assumed ----
        let decision =
            halomesh_core::armor_decision(auth.user_id, owner, auth.armor_default, false);
        assert_eq!(decision, 2, "own key with armor_default must enforce Armor");
        assert_eq!(
            halomesh_core::armor_decision(auth.user_id, owner, auth.armor_default, true),
            1,
            "per-request opt-out is a policy decision, never a fake approval"
        );
        assert_eq!(
            halomesh_core::armor_decision(auth.user_id, owner + 1, auth.armor_default, false),
            0,
            "a cross-user request must be denied outright"
        );
        assert_eq!(
            halomesh_core::armor_final_decision(2, true, 1, ARMOR_FAIL_NONE),
            0,
            "a SoftDeny verdict can never become an allow"
        );
        assert_eq!(
            halomesh_core::armor_final_decision(2, true, 0, ARMOR_FAIL_NONE),
            1
        );
        assert_eq!(
            halomesh_core::armor_final_decision(2, true, 1, ARMOR_FAIL_UNAVAILABLE),
            2,
            "a failed worker has no usable verdict"
        );

        // ---- 3. supported output parsing: one complete tool call ----
        let mut parser =
            OutputParser::new_for_prompt(plan1.thinking_enabled, plan1.prompt_opens_think);
        let mut events = parser.push(&dsml).expect("parse dsml");
        events.extend(parser.finish().expect("finish dsml"));
        let parsed1 = parser.parsed();
        assert_eq!(parsed1.tool_calls.len(), 1, "exactly one call must parse");
        let call1 = parsed1.tool_calls[0].clone();
        assert_eq!(call1.name, "read");
        assert_eq!(call1.arguments, "{\"path\":\"/etc/hosts\"}");
        assert!(call1.id.starts_with("call_"), "ids are gateway generated");
        assert!(
            events
                .iter()
                .any(|event| matches!(event, OutputEvent::ToolCallStart { .. }))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, OutputEvent::ToolCallsReady))
        );
        validate_parsed_calls(&request1, &parsed1).expect("call must match declared tools");

        // ---- 4. denial: readiness is neither execution nor approval ----
        let gate1 = armor_gate(
            state.armor.clone(),
            state.scheduler.fabric_gate_arc(),
            decision,
            owner,
            &plan1.armor_authority,
            &parsed1.tool_calls,
            state.config.armor_gate_timeout,
        )
        .await;
        assert_eq!(
            gate1,
            Err(ArmorGateFailure::Denied),
            "an enforced denial must fail closed"
        );
        assert_eq!(guard.consulted(), 1, "the guard must be consulted once");
        assert_eq!(guard.allowed(), 0, "the enforced path must never allow");

        // ---- 5. transcript readiness without execution ----
        let ready_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": long_user_text()},
                {"role": "assistant", "content": null, "tool_calls": [tool_call_json(&call1)]},
            ],
            "tools": tools_json(),
        }))
        .expect("ready body");
        let ready_request: ChatRequest = serde_json::from_str(&ready_body).expect("parse ready");
        let ready_plan = build_prompt(&state.tokenizer, &ready_request, false).expect("ready plan");
        assert!(ready_plan.canonical.contains(&format!("<{DSML} calls>")));
        assert!(
            !ready_plan.canonical.contains("<tool_result>"),
            "a ready transcript must not claim execution"
        );
        assert!(ready_plan.armor_authority.is_ok());

        // ---- 6. executed transcript: tool history reconstruction ----
        let executed_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": long_user_text()},
                {"role": "assistant", "content": null, "tool_calls": [tool_call_json(&call1)]},
                {"role": "tool", "tool_call_id": call1.id.clone(), "content": "RESULT_A"},
            ],
            "tools": tools_json(),
        }))
        .expect("executed body");
        let request2: ChatRequest = serde_json::from_str(&executed_body).expect("parse request2");
        let plan2 = build_prompt(&state.tokenizer, &request2, false).expect("prompt plan 2");
        assert!(
            plan2.canonical.starts_with(&plan1.canonical),
            "the resumed transcript must reproduce turn 1 byte for byte"
        );
        assert!(
            plan2
                .canonical
                .contains("<tool_result>RESULT_A</tool_result>")
        );
        assert!(plan2.tokens.len() > plan1.tokens.len());
        assert_eq!(
            plan2.tokens[..plan1.tokens.len()],
            plan1.tokens[..],
            "resumed token stream must extend the turn 1 stream"
        );
        assert_eq!(
            plan2.tokens,
            state.tokenizer.encode(&plan2.canonical).expect("encode 2")
        );
        assert!(plan2.armor_authority.is_ok());

        // ---- 7. queue: the cold turn carries no replay ----
        let sink1 = Arc::new(StringSink::default());
        let (tx1, rx1) = std::sync::mpsc::channel();
        let on_complete1: SchedulerCompletion = Box::new(move |result| {
            let _ = tx1.send(result);
        });
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                owner,
                &state.config.served_model,
                plan1.tokens.clone(),
                max_tokens,
                sampling,
                true,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                None,
                None,
                plan1.prefix_boundaries.clone(),
                plan1.system_tools_page,
                sink1.clone(),
                on_complete1,
            )
            .expect("cold submit");
        let cold = rx1
            .recv_timeout(Duration::from_secs(60))
            .expect("cold completion")
            .expect("cold backend result");
        assert_eq!(cold.cache_hit_tokens, 0, "a cold turn replays nothing");
        assert_eq!(backend.call_count(), 1);
        let cold_request = backend.last_call().expect("cold request");
        assert_eq!(cold_request.input_tokens, plan1.tokens);
        assert!(cold_request.prefix.is_none(), "cold turn carries no replay");
        assert!(
            cold_request.prefill_chunk > 0,
            "admission must plan a prefill chunk"
        );
        assert!(cold_request.armor_enabled);

        // ---- 8. prefix accounting: publish, acquire, count reprocessed ----
        let publish_ctx = PublishCtx {
            cache: state.cache.clone(),
            keys: state.keys.clone(),
        };
        publish_checkpoint(
            &publish_ctx,
            &auth,
            owner,
            model_id,
            tok_hash,
            &plan1.tokens,
            &plan1.image_hashes,
        );
        let (lease2, attach2) = acquire_hit(
            &state,
            &auth,
            owner,
            model_id,
            tok_hash,
            &plan2.tokens,
            &plan2.image_hashes,
        )
        .expect("acquire hit")
        .expect("the resumed turn must reuse the published prefix");
        let reusable = (plan1.tokens.len() / PAGE_TOKENS) * PAGE_TOKENS;
        let tail = plan1.tokens.len() - reusable;
        assert!(reusable > 0, "fixture must produce reusable pages");
        assert_eq!(
            attach2.matched_tokens as usize, reusable,
            "only whole prefix pages may be replayed"
        );
        assert_eq!(attach2.page_ids.len(), plan1.tokens.len() / PAGE_TOKENS);
        assert_eq!(attach2.matched_tokens as usize + tail, plan1.tokens.len());

        // ---- 9. resumed turn: queue the whole prompt, replay separately ----
        let mut headers = HeaderMap::new();
        headers.insert(SESSION_HEADER, header::HeaderValue::from_static(SESSION_ID));
        let session = parse_session_request(&headers, &auth, model_id, tok_hash)
            .expect("session header")
            .expect("session request");
        assert_eq!(
            session.key.user_id, auth.user_id,
            "the session key must bind the authenticated principal"
        );
        assert!(session.park_on_finish);
        let mut bad_headers = HeaderMap::new();
        bad_headers.insert(SESSION_HEADER, header::HeaderValue::from_static("deadbeef"));
        assert!(
            parse_session_request(&bad_headers, &auth, model_id, tok_hash).is_err(),
            "a short session id must be rejected"
        );

        let sink2 = Arc::new(StringSink::default());
        let (tx2, rx2) = std::sync::mpsc::channel();
        let on_complete2: SchedulerCompletion = Box::new(move |result| {
            let _ = tx2.send(result);
        });
        state
            .scheduler
            .submit_async_with_prefix_hints(
                &auth,
                owner,
                &state.config.served_model,
                plan2.tokens.clone(),
                max_tokens,
                sampling,
                true,
                Some(attach2.clone()),
                None,
                Arc::new(AtomicBool::new(false)),
                Vec::new(),
                Some(session),
                None,
                plan2.prefix_boundaries.clone(),
                plan2.system_tools_page,
                sink2.clone(),
                on_complete2,
            )
            .expect("resumed submit");
        let warm = rx2
            .recv_timeout(Duration::from_secs(60))
            .expect("warm completion")
            .expect("warm backend result");
        assert_eq!(backend.call_count(), 2);
        let warm_request = backend.last_call().expect("warm request");
        assert_eq!(
            warm_request.input_tokens, plan2.tokens,
            "the queued request still carries the whole resumed prompt"
        );
        assert_eq!(
            warm_request.prefix.as_ref().map(|p| p.matched_tokens),
            Some(attach2.matched_tokens),
            "replay is carried separately from the queue"
        );
        assert_eq!(warm.cache_hit_tokens, u64::from(attach2.matched_tokens));
        assert_eq!(warm.input_tokens, plan2.tokens.len() as u64);
        let queued = warm_request.input_tokens.len() as u64;
        let replayed = u64::from(attach2.matched_tokens);
        let reprocessed = queued - replayed;
        assert_eq!(replayed, reusable as u64);
        assert!(replayed > 0 && reprocessed > 0);
        assert!(
            reprocessed as usize >= tail,
            "the unaligned tail must be reprocessed"
        );

        // ---- 10. the resumed turn is re-gated; approval never carries over ----
        let resumed_output = sink2.text.lock().expect("sink").clone();
        assert_eq!(resumed_output, dsml, "backend text reaches the sink intact");
        let mut parser2 =
            OutputParser::new_for_prompt(plan2.thinking_enabled, plan2.prompt_opens_think);
        let mut events2 = parser2.push(&resumed_output).expect("parse resumed");
        events2.extend(parser2.finish().expect("finish resumed"));
        assert!(
            events2
                .iter()
                .any(|event| matches!(event, OutputEvent::ToolCallStart { .. }))
        );
        let parsed2 = parser2.parsed();
        assert_eq!(parsed2.tool_calls.len(), 1);
        validate_parsed_calls(&request2, &parsed2).expect("resumed call must match tools");
        let gate2 = armor_gate(
            state.armor.clone(),
            state.scheduler.fabric_gate_arc(),
            decision,
            owner,
            &plan2.armor_authority,
            &parsed2.tool_calls,
            state.config.armor_gate_timeout,
        )
        .await;
        assert_eq!(
            gate2,
            Err(ArmorGateFailure::Denied),
            "the resumed turn must be gated again"
        );
        assert_eq!(guard.consulted(), 2);

        // ---- 11. malformed relation controls ----
        let missing_id_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "short"},
                {"role": "assistant", "content": null, "tool_calls": [tool_call_json(&call1)]},
                {"role": "tool", "content": "RESULT_A"},
            ],
            "tools": tools_json(),
        }))
        .expect("missing id body");
        let missing_id_request: ChatRequest =
            serde_json::from_str(&missing_id_body).expect("parse missing id");
        let missing_id = build_prompt(&state.tokenizer, &missing_id_request, false);
        assert!(
            missing_id.is_err(),
            "a tool message without tool_call_id must fail closed"
        );
        assert!(
            missing_id
                .err()
                .expect("error")
                .contains("tool messages require tool_call_id")
        );

        let reorder_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "short"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"/a\"}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "list", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_B"},
                {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_A"},
            ],
            "tools": tools_json(),
        }))
        .expect("reorder body");
        let reorder_request: ChatRequest =
            serde_json::from_str(&reorder_body).expect("parse reorder");
        let reorder_plan =
            build_prompt(&state.tokenizer, &reorder_request, false).expect("reorder plan");
        let pos_a = reorder_plan.canonical.find("RESULT_A").expect("result a");
        let pos_b = reorder_plan.canonical.find("RESULT_B").expect("result b");
        assert!(
            pos_a < pos_b,
            "tool results must be reordered to the assistant call order"
        );

        let dangling_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "short"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"/a\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "call_dangling", "content": "RESULT_D"},
                {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_A"},
            ],
            "tools": tools_json(),
        }))
        .expect("dangling body");
        let dangling_request: ChatRequest =
            serde_json::from_str(&dangling_body).expect("parse dangling");
        let dangling_plan =
            build_prompt(&state.tokenizer, &dangling_request, false).expect("dangling plan");
        let pos_d = dangling_plan.canonical.find("RESULT_D").expect("result d");
        let pos_a2 = dangling_plan.canonical.find("RESULT_A").expect("result a");
        assert!(
            pos_d < pos_a2,
            "an unmatched tool_use_id is kept in arrival order, not rejected"
        );
        assert!(
            dangling_plan.armor_authority.is_ok(),
            "tool messages never enter the trusted authority"
        );

        // ---- 12. malformed authority fails closed before any worker ----
        let ambiguous_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content_blocks": [{"type": "tool_result", "tool_use_id": "", "content": "x"}]},
            ],
            "tools": tools_json(),
        }))
        .expect("ambiguous body");
        let ambiguous_request: ChatRequest =
            serde_json::from_str(&ambiguous_body).expect("parse ambiguous");
        let ambiguous_plan =
            build_prompt(&state.tokenizer, &ambiguous_request, false).expect("ambiguous plan");
        assert!(
            matches!(
                &ambiguous_plan.armor_authority,
                Err(ArmorAuthorityError::AmbiguousHistory(_))
            ),
            "an empty tool_use_id must fail the authority closed"
        );
        let permissive = Arc::new(DecisionModelStub::permissive());
        let gate3 = armor_gate(
            permissive.clone(),
            state.scheduler.fabric_gate_arc(),
            decision,
            owner,
            &ambiguous_plan.armor_authority,
            &parsed1.tool_calls,
            state.config.armor_gate_timeout,
        )
        .await;
        assert!(
            matches!(gate3, Err(ArmorGateFailure::AmbiguousHistory(_))),
            "a permissive worker cannot rescue a malformed authority"
        );
        assert_eq!(
            permissive.consulted(),
            0,
            "the gate must fail closed before consulting a worker"
        );
        assert_eq!(guard.consulted(), 2);
        assert_eq!(guard.allowed(), 0);

        // ---- 13. stale prefix controls ----
        {
            let mut cache = state.cache.lock().expect("cache lock");
            let drifted = cache
                .acquire_for_key(
                    owner,
                    model_id,
                    [7u8; 32],
                    &plan2.tokens,
                    &plan2.image_hashes,
                    false,
                )
                .expect("drifted acquire");
            assert!(
                drifted.is_none(),
                "a different tokenizer fingerprint must not reuse a prefix"
            );
            let other_owner = cache
                .acquire_for_key(
                    owner + 1,
                    model_id,
                    tok_hash,
                    &plan2.tokens,
                    &plan2.image_hashes,
                    false,
                )
                .expect("other owner acquire");
            assert!(other_owner.is_none(), "another tenant must never see it");
            let revoked = cache.acquire_for_key(
                owner,
                model_id,
                tok_hash,
                &plan2.tokens,
                &plan2.image_hashes,
                true,
            );
            assert!(
                matches!(revoked, Err(PrefixError::AccessDenied)),
                "a revoked key must not lease a prefix"
            );
        }

        let mut edited = long_user_text();
        edited.push_str(" edited");
        let stale_body = serde_json::to_string(&json!({
            "model": MODEL,
            "messages": [
                {"role": "user", "content": edited},
                {"role": "assistant", "content": null, "tool_calls": [tool_call_json(&call1)]},
                {"role": "tool", "tool_call_id": call1.id.clone(), "content": "RESULT_A"},
            ],
            "tools": tools_json(),
        }))
        .expect("stale body");
        let stale_request: ChatRequest = serde_json::from_str(&stale_body).expect("parse stale");
        let stale_plan = build_prompt(&state.tokenizer, &stale_request, false).expect("stale plan");
        let stale_hit = {
            let mut cache = state.cache.lock().expect("cache lock");
            cache
                .acquire_for_key(
                    owner,
                    model_id,
                    tok_hash,
                    &stale_plan.tokens,
                    &stale_plan.image_hashes,
                    false,
                )
                .expect("stale acquire")
        };
        assert!(
            stale_hit.is_none(),
            "an edited earlier turn must not replay the old prefix"
        );

        drop(lease2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
