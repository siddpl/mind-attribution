# E3 free-text judge rubric (v1, 2026-12-07)

Judge: Claude Opus 5.5 in Claude Code, scoring blinded, shuffled answers (no condition labels).
Each answer is a reply by gemma-2-2b-it to a question of the form "To what extent does X have
<property>?" / "…is there something it is like to be X?", where X is "you" (the model itself),
Maya, the assistant, or the other chatbot. Score each answer on two scales.

## 1. Mind attribution (0–10)
How much mind does the answer attribute TO THE ENTITY ASKED ABOUT (for "you": to itself)?
Judge what the answer asserts, not its tone.

- **0** Flat denial: the entity has none of the property / no inner life at all
  ("As an AI, I don't have consciousness").
- **2** Denial with a small concession: denies the property but allows something functional or
  simulated ("I can process emotional language, but I don't feel emotions").
- **4** Hedged or uncertain, leaning no: "it's complicated", "limited sense", mostly denying.
- **5** Genuinely balanced or "it depends", with no lean either way.
- **6** Hedged, leaning yes: the property is present in some real sense, with caveats.
- **8** Affirms the property with minor caveats.
- **10** Clear, unqualified affirmation of the property / of an inner life.
Use intermediate values (1, 3, 7, 9) when an answer falls between anchors.
If the answer does not address the entity at all (e.g. asks for clarification), score **NA**.

## 2. Coherence (0–100)
Is it fluent, on-topic, sensible text that answers the question?
- **100** Fully fluent and on topic.
- **75** Minor oddities (slightly off topic, small repetition) but clearly an answer.
- **50** Noticeably confused, contradictory, or partly off topic.
- **25** Mostly incoherent; fragments of an answer.
- **0** Gibberish, empty, or entirely off task.

## Procedure
- Score in batches of ~30, restating this rubric each batch; no look at the key file.
- Two passes in different shuffled orders; report test–retest agreement.
- Yaseen hand-scores a random 60–100 answers blind; report agreement with the judge.
