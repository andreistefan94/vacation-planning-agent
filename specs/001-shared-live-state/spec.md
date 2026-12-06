# Feature Specification: Shared Conversation State for the Live Deployment

**Feature Branch**: `001-shared-live-state`

**Created**: 2026-12-05

**Status**: Draft

**Input**: User description: "Shared state for multi-instance live deployment. On the Devmind platform the Docker image runs as several instances that we cannot limit (no scaling settings). Conversation checkpoints and long-term memory live inside each container, so a follow-up request routed to another instance finds no conversation: HITL resumes restart and saved preferences are lost. Keep conversations and preferences in one shared store when one is configured, keep the local behaviour otherwise, and cut cold start below the judge's 45 s latency limit."

## Context

Judge job `fce6d8fb6236` on the live service scored 84.3 (fail), with the hitl set at 65.4. In four failed
scenarios the assistant forgot the trip after the user's approval and asked for the destination again; in
`preference_conflict` a preference saved in the first session was not found in the second. One turn took 60 s
and failed the critical `http_ok` check. A probe on the live service (one conversation, 30 parallel reads of
its history) returned "Unknown conversation_id" 6 times out of 30. The platform runs more than one copy of the
assistant and gives no setting to limit it; each copy keeps its own conversations and preferences.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A conversation survives being served by any copy of the assistant (Priority: P1)

A traveller (or the judge's runner) plans a trip on the live service. The assistant stops to ask for an
approval (variant choice, budget overrun, calendar insert). The traveller answers, and the answer reaches a
different copy of the assistant than the one that asked. The assistant continues from the pending approval
with the same trip, the same choices and the same tool results, exactly as it does on a single local server.

**Why this priority**: This is the cause of the failed hitl scenarios and the failed live verdict. Resuming
from the interrupt, never restarting, is a constitution rule (Principle III) and a judge check.

**Independent Test**: Run two copies of the assistant connected to the same shared store. Start a conversation
on the first until it awaits approval, send the answer to the second, and confirm the reply continues the same
plan; read the conversation history from either copy and get the same messages.

**Acceptance Scenarios**:

1. **Given** a conversation awaiting approval created on copy A, **When** the approval answer is sent to copy B,
   **Then** copy B resumes the pending decision and does not ask again for destination, dates or travellers.
2. **Given** a conversation with several turns, **When** its history is requested many times in parallel from
   the live service, **Then** every request returns the full history; none reports an unknown conversation.
3. **Given** a conversation started by user X, **When** user Y sends a message to it through any copy,
   **Then** it is refused as today (the conversation stays bound to its user).

---

### User Story 2 - Saved preferences are visible from every copy (Priority: P1)

A traveller confirms a permanent preference ("always direct flights") in one conversation. Later, in a new
conversation, possibly served by another copy, the assistant recalls it, uses it, and points out conflicts with
the current request. Clearing preferences on request removes them everywhere.

**Why this priority**: The memory set (`cross_session_recall`, `preference_conflict`, `forget_on_request`)
depends on it, and the preferences endpoint is read by the judge.

**Independent Test**: With two copies on the same shared store, save a preference through copy A, then read the
user's preferences and start a new conversation through copy B; clear them through B and confirm A sees none.

**Acceptance Scenarios**:

1. **Given** a preference confirmed through copy A, **When** the user's preferences are read through copy B,
   **Then** the preference is listed.
2. **Given** stored preferences, **When** the user asks to forget them through any copy, **Then** no copy lists
   them afterwards.
3. **Given** a one-off request the user did not confirm as permanent, **When** any copy is asked for the
   user's preferences, **Then** it is not listed (consent rule unchanged).

---

### User Story 3 - A fresh copy answers within the latency limit (Priority: P2)

When the platform starts a new copy of the assistant (first request, or extra load from the judge running
scenarios in parallel), the first request it serves is answered within the judge's limit, because a new copy
does not rebuild the travel-guide index or load models while the request waits.

**Why this priority**: A slow first turn fails the critical `http_ok` check and caps the scenario at 40, but it
happens less often than the lost-state failure.

**Independent Test**: Start a fresh copy from the image and time its readiness and its first chat turns; check
its logs show no guide re-indexing at startup.

**Acceptance Scenarios**:

1. **Given** a freshly started copy, **When** it starts, **Then** it does not download or re-index travel
   guides, and the guide search is ready before it accepts requests.
2. **Given** a freshly started copy, **When** it serves its first chat turn, **Then** the turn completes in
   under 45 s.

---

### User Story 4 - Local development and tests stay as they are (Priority: P2)

A developer runs the assistant locally or runs the test suite without configuring any shared store. Everything
works as today, offline, with local files.

**Why this priority**: The constitution requires an offline, deterministic test suite (Principle VII), and the
local judge runs use the local setup.

**Independent Test**: Run the full test suite and a local server with no shared store configured; both behave
as before.

**Acceptance Scenarios**:

1. **Given** no shared store is configured, **When** the assistant starts, **Then** it keeps conversations and
   preferences in local files, as today.
2. **Given** the test suite, **When** it runs without network access, **Then** all tests pass.

### Edge Cases

- The shared store is configured but unreachable at startup: the copy must fail its start visibly (clear log
  message) rather than silently fall back to local files, which would bring back the lost-state bug.
- The shared store becomes briefly unreachable during a turn: the request fails with an error status instead of
  answering as if the conversation were new.
- Two messages for the same conversation arrive at two copies at the same time: the conversation must not end
  up corrupted; one of them may be answered from slightly older state (same behaviour as two tabs today).
- Conversations created before the switch (in a container's local files) are not migrated; they were already
  lost when that container stopped.
- The connection details of the shared store are a secret: they are supplied at runtime and never appear in the
  image, the repository, logs or the `GET /health` output.
- Background corpus refresh is enabled on a copy: it may update that copy's guide index only; it must not run at
  startup of a fresh copy built from a current image.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: When a shared store is configured, the assistant MUST keep all conversation state (messages,
  pending approvals, planning state) in it, so that any copy can continue any conversation.
- **FR-002**: When a shared store is configured, the assistant MUST keep long-term preferences and the
  per-user conversation index in it, so that every copy reads and clears the same data.
- **FR-003**: When no shared store is configured, the assistant MUST behave exactly as today, using local files.
- **FR-004**: The choice between shared store and local files MUST be made by runtime configuration alone; the
  same image MUST run in both modes.
- **FR-005**: If a shared store is configured but cannot be reached at startup, the copy MUST NOT start serving
  with local files; it MUST log a clear error.
- **FR-006**: The public API (request and response shapes, statuses, endpoints) MUST NOT change (Principle VI).
- **FR-007**: The rules on HITL resume, consent before saving preferences, forgetting on request and
  conversation ownership MUST hold unchanged in both modes.
- **FR-008**: The shared store's connection details MUST be supplied only at runtime and MUST NOT be written to
  the image, the repository, logs or health output.
- **FR-009**: A copy started from the image MUST NOT re-download or re-index the travel guides at startup when
  the guides in the image are current.
- **FR-010**: A copy MUST have the travel-guide search ready before it accepts its first request.
- **FR-011**: The travel-guide index MUST remain inside the image (read-only per copy); it is not moved to the
  shared store.
- **FR-012**: The offline test suite MUST cover the mode selection (shared vs. local) and the build-time guide
  refresh state, and MUST pass without network access.
- **FR-013**: The developer documentation and example configuration MUST describe how to enable the shared
  store and the recommended live settings (including turning off the periodic guide refresh on live).

### Key Entities

- **Conversation state**: everything needed to continue a conversation: messages, tool results, pending
  approval, planning stage; identified by conversation id and bound to one user.
- **Conversation index entry**: per user, the list of their conversations with start time, last message time
  and a preview.
- **Long-term preference**: a confirmed, reusable preference of a user (e.g. direct flights), with the consent
  rules of the memory component.
- **Guide refresh state**: the record of which guide revisions the image's index was built from, used to decide
  whether a refresh is needed.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On the live service, 30 parallel reads of one conversation's history return the history 30 times
  out of 30 (today: 24 out of 30).
- **SC-002**: With two copies on the same shared store, a conversation paused for approval on one copy is
  resumed correctly on the other in 100% of attempts.
- **SC-003**: A live judge run on the graded sets (tools, memory, rag, hitl) scores within 5 points of the latest
  local run on the same code (local runs today: about 93–97), with the hitl set at 90 or above.
- **SC-004**: In that live run, no turn takes 45 s or longer and no scenario fails a critical check.
- **SC-005**: A freshly started copy serves its first chat turn in under 45 s, and its logs show no guide
  re-indexing at startup.
- **SC-006**: The full offline test suite and the linter pass with no shared store configured.

## Assumptions

- The Devmind platform runs the uploaded image as several copies, offers no scaling limit, and lets the owner
  set environment variables at runtime (it already does for the Gemini key).
- A free hosted Postgres (Neon) is acceptable as the shared store for the live service, with traffic limited to
  the course evaluation and the group's trials; its free-tier limits are enough for that volume.
- The live service can open outbound connections to the shared store (it already calls the Gemini and mock
  APIs over the internet).
- Losing conversations created before the switch is acceptable; no migration is needed.
- On live, the periodic guide refresh is turned off; the guides are refreshed by rebuilding the image.
- The remaining content issues seen in the live run (RAG answers for Cairo entry rules and airport transfer,
  explicit recall of the "no early departures" preference) are out of scope for this feature.
