# Results: Agent (Track A) vs Fine-tuned T5 (Track B)

Test split, 97 sentences scored for both systems (matched by id). Gold references from `corpus-dataset/splits/test.jsonl`.
Predictions: agent `my-agent-app/predictions/test/A3.jsonl`, T5 `training/predictions/B2.jsonl`.
Metrics: character-level BLEU (sacrebleu, `tokenize="char"`), BERTScore F1 (`bert-base-multilingual-cased`), exact match
against any reference. This file was generated from those prediction files.

## Table 1. Overall results

Per-register columns are BLEU.

| System | BLEU | BERTScore F1 | Exact match | teineigo (n=26) | sonkeigo (n=13) | kenjogo (n=11) | no_change (n=47) | Sec / sentence | Tokens / sentence | API calls / sentence |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 Copy input | 90.32 | 0.941 | 45 (46%) | 83.48 | 54.53 | 37.19 | 99.90 | 0 | 0 | 0 |
| B2 Fine-tuned T5 | 82.71 | 0.960 | 45 (46%) | 84.43 | 67.78 | 67.12 | 83.24 | 2.5 | 0 (local) | 0 |
| A3 Agent (full) | 87.01 | 0.961 | 48 (49%) | 75.87 | 65.44 | 59.23 | 95.80 | 27.9 | 4,976 | 4.9 |

- Agent: 87 of 97 sentences approved by the reviewer; 10 ended in the conservative fallback.
- T5 runs locally, so it uses no API tokens. Seconds per sentence depend on the hardware.
- **Copy input has the highest BLEU** because 47 of the 97 sentences should stay unchanged and BLEU rewards
  copying. Compare systems per register, not only on the overall BLEU.
- The agent was evaluated before the later sonkeigo fix (no 様 on titles, no honorifics on things).

## Table 2. Example outputs (main paper)

| # | Register | Casual input | English meaning | Reference | Agent (A3) | Fine-tuned T5 (B2) | BLEU / F1 (Agent) | BLEU / F1 (T5) | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | teineigo | 経済的に親から独立しているから、アルバイトができるまで、奨学金を仰がなければならないんです。 | I'm financially independent from my parents, so until I can get a part-time job, I have to rely on a scholarship. | 経済的に親から独立しているので、アルバイトができるまで、奨学金を仰がなければならないんです。 | 経済的に親から独立いたしておりますので、アルバイトができるまで、奨学金をいただかなければなりません。 | 経済的に親から独立しているから、アルバイトができるまで、奨学金を仰がなければならないんです。 | 62 / 0.90 | 92 / 0.99 | Agent over-converted to humble (kenjogo) forms; T5 closer to the reference |
| 2 | sonkeigo | 部屋に入る。 | (Someone) enters the room. | 部屋にお入りになります。 | 部屋にお入りになります。 | 部屋に入られます。 | 100 / 1.00 | 22 / 0.91 | Agent exact; T5 used a valid but different respectful form |
| 3 | sonkeigo | 車を直した。 | (Someone) fixed the car. | 車をお直しになりました。 | 車を直し致しました。 | 車をお直しになりました。 | 29 / 0.87 | 100 / 1.00 | Agent used a humble form (wrong direction); T5 exact |
| 4 | kenjogo | デザインを変える。 | (I) will change the design. | デザインを変更いたします。 | デザインを変更いたします。 | デザインを変えさせていただきます。 | 100 / 1.00 | 39 / 0.88 | Agent exact; T5 used a valid but different humble form |
| 5 | no_change | 原因は友達が不定時に猫に餌をやるからで、プリンはお腹がすきすぎて、 | The cause is that a friend feeds the cat at irregular times, so Purin gets too hungry, | 原因は友達が不定時に猫に餌をやるからで、プリンはお腹がすきすぎて、 | 原因は友達が不定時に猫に餌をやるからで、プリンはお腹がすきすぎて、 | 原因は友達が不定時に猫に餌をやるからで、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹がすきすぎて、プリンはお腹が不定時に猫に餌をやるからで | 100 / 1.00 | 16 / 0.75 | Agent kept it unchanged (correct); T5 fell into a repetition loop |

## Table 3. More example outputs (appendix)

| # | Register | Casual input | English meaning | Reference | Agent (A3) | Fine-tuned T5 (B2) | BLEU / F1 (Agent) | BLEU / F1 (T5) | Note |
|---|---|---|---|---|---|---|---|---|---|
| 6 | teineigo | うっかりしてコップを割った。 | I carelessly broke a cup. | うっかりしてコップを割りました。 | うっかりしてコップを割りました。 | うっかりしてコップを割った。 | 100 / 1.00 | 70 / 0.92 | Agent correct; T5 left the plain form unchanged |
| 7 | sonkeigo | 彼は新しいパソコンを使う。 | He uses a new computer. | 彼は新しいパソコンをお使いになります。 | 彼は新しいパソコンをお使いになります。 | 彼は新しいパソコンをお使いになります。 | 100 / 1.00 | 100 / 1.00 | Both exact |
| 8 | kenjogo | イベントに参加する。 | (I) will join the event. | イベントに参加させていただきます。 | イベントに参加いたします。 | イベントに参加させていただきます。 | 46 / 0.90 | 100 / 1.00 | T5 exact; agent used a valid but different humble form |
| 9 | kenjogo | 彼は新しいパソコンを使う。 | (I) will use a new computer. | 新しいパソコンを使用いたします。 | 彼は新しいパソコンを使います。 | 彼は新しいパソコンを使います。 | 62 / 0.88 | 62 / 0.88 | Both only made it polite (no humble form) |
| 10 | no_change | 「外国語を勉強している人は、一度、自分の国の立場を出て、相手の立場に立って考えたら、どうですか。 | "For people studying a foreign language, how about once leaving your own country's viewpoint and thinking from the other side's?" | 「外国語を勉強している人は、一度、自分の国の立場を出て、相手の立場に立って考えたら、どうですか。 | 「外国語を勉強している人は、一度、自分の国の立場を出て、相手の立場に立って考えたら、どうですか。」 | 「外国語を勉強している人は、一度、自分の国の立場を出て、相手の立場に立って考えたら、どうですか。 | 98 / 0.97 | 100 / 1.00 | T5 correct; agent added a closing 」 that was not in the input |

**Notes on Tables 2 and 3**

- Examples were chosen to cover each register and to include both successes and failures of each system; they are not a
  random sample.
- Sentence-level BLEU and BERTScore are shown for illustration only; they are noisy for single short sentences, and a valid
  alternative phrasing (e.g. デザインを変えさせていただきます) can score low against a single reference. See Table 1 for the
  overall results.
- The English meanings were written by us and are not part of the dataset.
