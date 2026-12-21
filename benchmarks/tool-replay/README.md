# Release tool replay

Run the ten v0.23.0 prompts against one local snapshot. This opt-in Swift Testing suite submits twenty non-streaming requests to the in-process Basalt REST router with thinking off, then on. It uses seed 1 per request, temperature 0 and a 256-token limit. The earlier release script seeded the server at startup. The generated tool calls stay in memory and are never executed.

    swift test --parallel --filter ToolReplayTests
    BASALT_E2E=1 BASALT_TOOL_REPLAY_MODEL=/absolute/path/to/snapshot swift test -c release --filter ToolReplayModelTests

Inspect the latest run in `logs/tool-replay-YYYY-MM-DD.log` and the adjacent stats and frontier JSON files. Copy these snapshots before the next run. The test checks the HTTP and decoding contract. Model quality is reported separately for each case and mode, without a universal passing threshold.

- Legacy reproduces the old first-call substring check on a 120-code-point preview of the argument string for regular OpenAI responses.
- Strict checks one named function call, its envelope and the complete typed arguments against the requested values. It rejects missing range ends and extra fields. The patch case checks a single unified hunk changing foo to bar in main.swift. It does not attempt to apply the patch. The control checks for a completed non-empty answer with no call.
- A legacy hit can be a strict miss. For example, a correct filename alone used to pass the line-range task. A diff with the requested edit after character 120 can produce the opposite result.

Compare like-for-like snapshots and modes. The scores describe this fixed prompt set only.
