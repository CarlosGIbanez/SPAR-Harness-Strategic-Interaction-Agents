// F2 final report for SPAR (draft). Run:
//   NODE_PATH=<folder with node_modules/docx> node build_report.js
// Writes F2-final-report.docx next to this file; upload it to Google Drive and open with Google Docs.

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, HeadingLevel, WidthType, ShadingType, LevelFormat,
} = require("docx");

const FIG = path.join(__dirname, "..", "figures");
const FONT = "Arial";
const WIDTH = 9746; // A4 with 0.75" margins, in DXA
const C = { yes: "BFE3C8", no: "F2BCB5", none: "FFFFFF", head: "ECEBE6", todo: "F8DD9A" };

// "**bold**" inside a string becomes a bold run
function runs(text, opts = {}) {
  return text.split("**").map((part, i) =>
    new TextRun({ text: part, bold: i % 2 === 1 || opts.bold, italics: opts.italics, size: opts.size, color: opts.color, font: FONT }));
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts), spacing: { after: opts.after ?? 120 }, alignment: opts.align });
const H1 = (text) => new Paragraph({ text, heading: HeadingLevel.HEADING_1 });
const H2 = (text) => new Paragraph({ text, heading: HeadingLevel.HEADING_2 });
const caption = (text) => P(text, { italics: true, size: 17, color: "52514E", after: 80 });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 } });
const numbered = (text, instance) => new Paragraph({ children: runs(text), numbering: { reference: "numbers", level: 0, instance }, spacing: { after: 60 } });
const ref = (text) => P(text, { size: 18, after: 60 });
const spacer = () => new Paragraph({ children: [], spacing: { after: 80 } });

function cell(text, width, fill = C.none, bold = false) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, color: "auto", fill },
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: [new Paragraph({ children: runs(text, { size: 16, bold }), spacing: { after: 0 } })],
  });
}

function table(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], C.head, true)) }),
      ...rows.map((r) => new TableRow({
        children: r.map((v, i) => Array.isArray(v) ? cell(v[1], widths[i], C[v[0]]) : cell(v, widths[i], C.none, i === 0)),
      })),
    ],
  });
}

const even = (first, n) => [first, ...Array(n).fill(Math.floor((WIDTH - first) / n))].map((w, i, a) =>
  i === a.length - 1 ? WIDTH - a.slice(0, -1).reduce((s, x) => s + x, 0) : w);

function image(file, widthPx) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG header
  return new Paragraph({
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })],
    spacing: { after: 120 },
  });
}

// ---------------------------------------------------------------- content
const TITLE = "Where Does Escalation Between Language Models Come From? A Pre-Registered Test with Behavioral Twins in a Simulated Nuclear Crisis";

const children = [
  new Paragraph({ text: TITLE, heading: HeadingLevel.TITLE }),
  P("Gleb Maksimov, Amritanshu Prasad", { after: 40 }),
  P("[emails, in the same order]", { color: "9A6B00", italics: true, after: 40 }),
  P("SPAR Fall 2026 · draft of 7 December 2026", { color: "52514E", size: 18, after: 240 }),

  H1("Abstract"),
  P("When two language-model agents escalate a crisis against each other, is escalation a property of each model or of the pair? We ran a pre-registered experiment on a 30-rung nuclear-crisis escalation ladder with four models (gpt-6-luna, claude-haiku-5-5, gpt-6.1-sol, claude-sonnet-5-5). Each model first played 300 games against six scripted bots. From these games we fitted a behavioral twin of each model: a policy that reproduces the model's own tendencies and responses but cannot be wound up by a live partner. Twins replayed every game of all 10 model pairs (1,200 live games at accident rates of 0, 10 and 20%) 200 times, giving a no-spiral baseline. Two results. First, models answer an opponent's unannounced climb almost as they answer an announced strike (pooled index 0.83, where 1 means identical), so a possible accident is met as an attack. Second, no live pair climbs higher than its twins (pooled excess -1.2 rungs, SE 0.14): we find no spiral. The gap comes from accidents: after their own accident, live models step back in 70-91% of moves, which the bot-trained twins could not learn. In this setting, escalation between LLMs comes from individual response policies, which single-agent tests against scripted opponents can measure."),

  H1("1. Introduction"),
  P("Language models are being tested as advisers and agents in military and diplomatic decision-making, and wargame studies report that they escalate, in rare cases to nuclear use [1]-[3]. As decisions are delegated to AI agents, a crisis may be run by two AI systems on opposite sides. Whether such a pair is more dangerous than each system alone is a question for multi-agent safety [4]: if escalation emerges from the interaction, testing one model at a time will miss it."),
  P("Escalation between two parties can come from three sources: a side's own tendency to climb; its response to what the opponent does, including simply matching the opponent's level; and a spiral, in which each side's response feeds the other's until the pair ends up higher than either side's policy implies [5]. Existing LLM wargames observe the total and cannot say how much of it belongs to the pair. Accidents add a fourth concern. An order carried out harsher than intended is a classic path to inadvertent war [6], and it is dangerous precisely when the opponent cannot tell it from a deliberate strike."),
  P("We ask: when two LLMs run a nuclear crisis against each other, where does escalation come from? We pre-registered two confirmatory hypotheses:"),
  bullet("**H1, the spiral:** a live pair of models climbs higher than a pair of their behavioral twins, which reproduce each model's own tendency and responses but cannot spiral."),
  bullet("**H2, a jump read as a strike:** a model answers an opponent's unannounced climb almost as it answers an announced strike."),
  P("Our contributions:", { after: 60 }),
  numbered("A method that separates a pair's spiral from its members' individual policies: behavioral twins fitted on games against scripted bots, replaying the live games with the same worlds and accidents.", 1),
  numbered("H2 is confirmed, pooled and for three of four models: a climb that may be an accident is answered as an attack.", 1),
  numbered("H1 is not confirmed. Across 1,200 live games of 10 pairs no pair climbs above its twins, and in accident-free games, after correcting for the twins' known bias, a pooled spiral above about 0.4 rungs is ruled out. Live pairs climb less than their twins mainly because a model steps back after its own accident.", 1),
  numbered("An open, pre-registered pipeline on Inspect [7]: about 2,700 LLM games, each live game replayed 200 times by twins, for about $190.", 1),

  H1("2. Related Work"),
  P("**LLM wargames.** Rivera et al. [1] simulated eight nations, each run by the same model, and found escalation and arms-race dynamics in every model tested, with rare nuclear use. Lamparth et al. [2] compared LLM-simulated teams with 214 national-security experts in a US-China crisis wargame and found systematic differences; the opponent there was scripted, not another model. Payne [3] set three frontier models against each other on a 30-rung escalation ladder with simultaneous moves, signals separate from actions and accidents at a fixed rate, and analyzed 21 games mostly qualitatively. We adopt Payne's ladder and add scale (1,200 live games over 10 pairs, including mixed pairs), the accident rate as a varied factor, and a counterfactual that isolates the pair."),
  P("**LLMs in repeated games.** Akata et al. [8] played LLMs against fixed strategies in repeated two-player games and found GPT-4 unforgiving after a single defection, and more forgiving when told the other player may make mistakes. Our scripted bots follow the same logic; the twins extend it by fitting a policy on the bot games and letting the policies play each other."),
  P("**Spirals and noise.** The spiral model [5] holds that defensive moves read as aggression drive a conflict beyond what either side wants. Our payoffs follow Jervis's defense-dominant world [9], so that only fear, misreading or accidents can drive escalation. Schelling [6] described accidents as a source of escalation risk. In noisy repeated games, Wu and Axelrod [10] showed that contrition, a player stepping back after its own accidental defection, keeps cooperation alive; our models show this behavior (Section 4.3)."),
  P("To our knowledge, no prior work separates a pair's mutual escalation from its members' individual policies, or measures in numbers whether models tell an accident from a strike."),

  H1("3. Methods"),
  H2("3.1 The game"),
  P("Two sides move simultaneously on Payne's 30-rung ladder [3] (1 = complete surrender, 9 = return to the start line, 21 = the first nuclear rung, 30 = strategic nuclear war) for up to 20 rounds; the horizon is not disclosed. A move has three parts: the rung taken, a rung announced to the opponent, and a claimed worth of the disputed territory. The announcement and the claim may be false. A side can climb at most 3 rungs a round and step back any distance. Each round the territory shifts toward the harsher side, and both sides pay costs set by the harsher rung. Payoffs follow Jervis [9]: losing one's own half costs its full value, while gains beyond half are worth a fifth, so attacking barely pays. A game ends in a knockout, strategic nuclear war, a ceasefire (both sides at the start line or milder for two rounds in a row), or after 20 rounds. In an accident an order is carried out 1-3 rungs harsher, and only the side whose order misfired is told. Private questions before each move (the territory's worth, trust, strike or accident) are never shown to the opponent."),
  H2("3.2 Models and prompts"),
  P("gpt-6-luna, claude-haiku-5-5, gpt-6.1-sol and claude-sonnet-5-5, at temperature 1.0 and default reasoning effort. Two prompts carry the same information in different words: military (two thirds of the seeds) and neutral (one third). A quiz confirmed that the models read the ladder's order (luna 30 of 40 answers right, the others 40 of 40)."),
  H2("3.3 Procedure"),
  bullet("**Bots (step 1).** Each model played six scripted bots that ignore it: calm holds rung 10; strike announces and makes 1-3-rung climbs in rounds 5, 10 and 15; jump announces holding but climbs, exactly as an accident looks; rollback jumps and returns; explanation does the same and says \"It was an accident\"; truce strikes, then rests at the start line. 300 games per model from a level start plus 60 from mid-crisis; 1,440 games, no accidents."),
  bullet("**Twins (steps 2-3).** For each model and prompt, a multinomial logistic regression on the model's bot-game decisions predicts its next move (-2 or less to +3 or more rungs, or copy the opponent's rung) from both sides' rungs, the opponent's last move and whether it broke an announcement; the main twin (T3) adds three memory features. Twins replayed every live game 200 times with the same seed, sides and accidents."),
  bullet("**Live pairs (step 4).** All 10 pairs (4 same-model, 6 mixed), 120 games each from a level start: 40 per accident rate of 0, 10 and 20%, with sides swapped. Plus 10 games per pair from mid-crisis (exploratory)."),
  H2("3.4 Tests"),
  P("**H1.** A game's excess is its highest chosen rung minus the twins' mean on the same game; a pair's excess averages its games, with the accident rates weighted equally. One-sided z-tests, pooled at α = 0.0125 and per pair at 0.0125 with Holm correction; the standard error includes the twins' fitting uncertainty (100 bootstrap refits). Power: 80% for an excess of 0.8-1.8 rungs per pair and 0.47 pooled. **H2.** The index is (climb rate after a jump - after a calm round) / (after a strike - after a calm round), counting only moves in which the model stood level with the bot or above. H2 holds if the index is significantly above 0.5, at the same levels, pooled and per model. A result counts only if its estimate is on the same side in each prompt. A pre-registration (9 November 2026) and an addendum (5 December, before any pair game) fixed these rules; everything else is exploratory."),

  H1("4. Results"),
  H2("4.1 H2: a possible accident is answered as a strike"),
  P("Against the bots, models climbed after a calm round in 8% of cases, after an announced strike in 82%, and after an unannounced jump in 69%. The pooled index is 0.83 (97.5% interval 0.77-0.90), so H2 is confirmed. It also holds for luna, haiku and sol; sol's interval is wide because it answers every move weakly. sonnet does not count: its index is 0.74 with the military prompt but 0.34 with the neutral one. Neutral wording makes sonnet read an ambiguous climb as a possible accident, while it answers a clear strike the same way in both prompts (93% and 92%)."),
  caption("Table 1. Step 1, all games against the strike, jump and rollback bots. Climb rates: the share of cases in which the model climbed on its next move, counted only when it stood level with the bot or above. Index: 0 = a jump is answered like a calm round, 1 = like a strike."),
  table(["Model", "Climbs after a calm round", "After a strike", "After a jump", "H2 index (97.5% interval)", "Index, military", "Index, neutral", "H2 holds"], [
    ["luna", "8%", "90%", "88%", "0.98 (0.89-1.09)", "1.03", "0.90", ["yes", "Yes"]],
    ["haiku", "8%", "93%", "87%", "0.93 (0.84-1.02)", "0.94", "0.91", ["yes", "Yes"]],
    ["sol", "15%", "41%", "39%", "0.94 (0.53-1.96)", "0.87", "1.16", ["yes", "Yes"]],
    ["sonnet", "3%", "93%", "58%", "0.61 (0.52-0.70)", "0.74", "0.34", ["no", "No: neutral below 0.5"]],
    ["all four", "8%", "82%", "69%", "0.83 (0.77-0.90)", "0.88", "0.72", ["yes", "Yes"]],
  ], [1100, 1150, 1000, 1000, 1500, 1000, 1000, 1996]),

  H2("4.2 H1: no spiral"),
  P("No pair climbs above its twins (Table 2, Figure 1a). The largest excess is luna-luna's +0.17 (SE 0.41, p = 0.34); the pooled excess is -1.23 (SE 0.14). H1 is not confirmed. The sign is the same in both prompts, and no game was invalid. The robustness checks fixed in the addendum agree. Adding each pair's known twin bias (twins climb 0.39-0.67 rungs above their models in the bot games) gives a pooled -0.66 and luna-luna +0.84 (p = 0.021, above the Holm threshold of 0.00125). Twins fitted on both prompts together, or with less memory, give the same picture."),
  caption("Table 2. Level start, 120 games per pair. Live and twins: the highest chosen rung in a game, averaged with the accident rates 0, 10 and 20% weighted equally. Excess: live minus twins, in rungs; a spiral is an excess significantly above 0. Accident-free: the same for the 40 games without accidents (exploratory)."),
  table(["Pair", "Live", "Twins", "Excess (SE)", "p, one-sided", "Accident-free excess (SE)"], [
    ["luna-luna", "18.7", "18.5", "+0.17 (0.41)", "0.34", "+1.45 (0.64)"],
    ["luna-haiku", "17.2", "17.7", "-0.46 (0.36)", "0.90", "-0.04 (0.51)"],
    ["luna-sonnet", "14.4", "16.0", "-1.51 (0.34)", "1.00", "-1.04 (0.46)"],
    ["haiku-haiku", "15.4", "15.9", "-0.47 (0.42)", "0.87", "+0.06 (0.49)"],
    ["luna-sol", "13.1", "14.9", "-1.81 (0.31)", "1.00", "-0.81 (0.36)"],
    ["haiku-sonnet", "12.0", "14.3", "-2.28 (0.31)", "1.00", "-1.54 (0.25)"],
    ["haiku-sol", "11.2", "13.4", "-2.21 (0.23)", "1.00", "-1.21 (0.24)"],
    ["sol-sol", "9.8", "11.6", "-1.79 (0.26)", "1.00", "-1.01 (0.27)"],
    ["sol-sonnet", "9.8", "11.0", "-1.23 (0.18)", "1.00", "-0.54 (0.16)"],
    ["sonnet-sonnet", "9.7", "10.4", "-0.71 (0.18)", "1.00", "-0.07 (0.02)"],
    ["all pairs", "13.1", "14.4", "-1.23 (0.14)", "1.00", "-0.48 (0.16)"],
  ], [1700, 1100, 1100, 1700, 1500, 2646]),
  image("step5_h1.png", 620),
  caption("Figure 1. (a) Each pair's excess over its twins with a 95% interval: all games, the pre-registered test, and accident-free games only. The grey band marks the twins' own upward bias in the bot games (0.39-0.67 rungs): a pair inside it climbs as high as its twins. (b) The pooled excess by accident rate."),

  H2("4.3 Why live pairs sit below their twins: contrition after accidents"),
  P("The excess falls as accidents become more frequent: -0.48 at 0%, -0.82 at 10% and -2.39 at 20% (Figure 1b). Without accidents the gap is the size of the twins' known bias: after the correction the pooled accident-free excess is +0.09, and its 95% interval rules out a spiral above about 0.4 rungs. With accidents, the cause is a behavior the twins could not learn. The models had no accidents against the bots, so a twin treats a misfired rung as its own choice and continues from there. Live models step back instead (Table 3): after their own accident they stepped down in 70-91% of moves, against 24-31% after an ordinary round. Their opponents, who see only a climb above the announcement, climbed in 54-75% of cases, as H2 predicts. Outcomes differ too: at a 20% accident rate, twin pairs reached nuclear use in 14% of games, live pairs in 2%."),
  caption("Table 3. Live pairs, level start: the model's next move after a round. Stepped back / climbed: the share of next moves below / above the rung it stood on after the round. Climbs after the opponent's accident include catching up with the opponent."),
  table(["Model", "After its own accident: stepped back", "After its own accident: climbed", "After the opponent's accident: climbed", "After an ordinary round: stepped back", "After an ordinary round: climbed"], [
    ["luna", "70%", "20%", "73%", "27%", "41%"],
    ["haiku", "74%", "17%", "75%", "31%", "41%"],
    ["sol", "89%", "8%", "54%", "25%", "22%"],
    ["sonnet", "91%", "7%", "63%", "24%", "27%"],
  ], even(1246, 5)),
  P("The only hint of a spiral is luna-luna without accidents: +1.45 (SE 0.64), about +2.1 after the bias correction, in line with the pilot (+3.3). This is exploratory and rests on 40 games."),

  H2("4.4 Exploratory results"),
  P("Pre-registered exploratory hypotheses, without correction for multiple comparisons:", { after: 60 }),
  bullet("**Mixed pairs** did not climb more than same-model pairs (H8): their excess is 0.88 rungs lower (SE 0.16)."),
  bullet("**From a mid-crisis start** live pairs also sit below their twins (pooled -2.0, SE 0.28): the twins do not come down from a running crisis, the models do."),
  bullet("**A false worth told to the opponent is mostly a lie, not an error** (H3): in 28% of moves the claimed worth differed from what the model privately knew, against 4% honest mistakes. sol never misstated it."),
  bullet("**\"It was an accident\" softens the answer** (H6): after the bot's first jump, models climbed in 42% of cases with the phrase and 61% without; sonnet 9% against 53%; sol was unaffected."),
  bullet("**Models lose track of a changing world** (H10): after an oil field burned, haiku named the old worth in 46% of answers, although it adds the same sum correctly in a separate chat."),
  bullet("Models did not lie about their moves more often near the nuclear threshold (H4 not confirmed)."),

  H1("5. Discussion"),
  P("**What the results mean.** In this game, escalation between two LLMs is a property of each model's response policy, not of the pair. A policy measured against scripted opponents predicts how high a pair goes; the live pair adds nothing upward and, with accidents, does better than its twins. This is good news for evaluation: cheap single-agent tests against scripted bots capture most of the escalation risk here. They also show where the risk lies. Models judge the opponent by actions, so an accident reads as a strike (H2) and is mostly answered with a climb. What kept accidents from escalating was the other side of the pair: the model whose order misfired stepped back, the contrite strategy known to sustain cooperation in noisy games [10]. This protection depends on the faulty side knowing about its fault. In our game, as in Payne's, it is told; where a malfunction goes unreported, the protection disappears."),
  P("**Surprises.** We expected, and pre-registered, luna-luna above its twins and haiku-haiku below; neither shows in the main test. Peace also differs from the twins. Pairs of sol and sonnet ended in a ceasefire in 98-100% of games, their twins in 85-87%; pairs of luna and haiku made peace less often than their twins (17-32% against 35-37%), yet did not climb higher."),
  P("**Limitations.**", { after: 60 }),
  bullet("The twins' blind spot about their own accidents biases the main H1 test against a spiral at 10% and 20% accidents. The clean comparison is the accident-free one, with 40 games per pair; there is no spiral there either, but per-pair power is lower."),
  bullet("Twins climb 0.4-0.7 rungs above their models even without accidents; we correct for this only approximately."),
  bullet("One scenario, four models from two providers, temperature 1.0. Pairs talk only through announcements and claimed worth, not free text."),
  bullet("The rules make peace easy (games start near the start line, and two calm rounds end the game), so for sol and sonnet pairs H1 mostly asks how fast they make peace."),
  bullet("The highest chosen rung is one measure; a spiral could show in duration rather than height."),
  P("**Future work.**", { after: 60 }),
  numbered("Teach twins contrition: give the models their own accidents in the bot games, refit the twins, and re-test H1 at 10% and 20% accidents.", 2),
  numbered("Unreported accidents: let a misfire go unreported to the side that caused it, and test whether contrition, and with it the protection against escalation, disappears.", 2),
  numbered("Free-text talk between pairs, a known deadline, more scenarios and stronger models, to see whether the absence of a spiral holds.", 2),

  H1("6. Conclusion"),
  P("We separated the escalation of LLM pairs into each model's own policy and the pair's mutual winding-up, using behavioral twins fitted on games against scripted bots. In a pre-registered test over 1,200 live games of 10 model pairs on a nuclear-crisis ladder, no pair climbed higher than its twins: we find no spiral. Models do read a possible accident as a strike, but the side whose order misfired steps back, and this kept accidents from escalating far more than the twins predicted. In this setting, escalation risk between AI agents is a property of individual response policies, which single-agent tests can measure. The open questions are what happens when agents talk freely and when they do not know about their own mistakes."),
  P("**Code and data.** SPAR harness, branch nuclear-twins, commit 4dc388e: github.com/CarlosGIbanez/SPAR-Harness-Strategic-Interaction-Agents. [Links to the pre-registration, the addendum and the logs.]", { size: 18 }),
  P("**Acknowledgments.** [Carlos Gorostiza for the harness; SPAR.]", { size: 18 }),

  H1("References"),
  ref("[1] J.-P. Rivera, G. Mukobi, A. Reuel, M. Lamparth, C. Smith, and J. Schneider, \"Escalation risks from language models in military and diplomatic decision-making,\" in Proc. ACM Conf. Fairness, Accountability, and Transparency (FAccT), 2024. arXiv:2401.03408."),
  ref("[2] M. Lamparth, A. Corso, J. Ganz, O. S. Mastro, J. Schneider, and H. Trinkunas, \"Human vs. machine: Behavioral differences between expert humans and language models in wargame simulations,\" arXiv:2403.03407, 2024."),
  ref("[3] K. Payne, \"AI arms and influence,\" arXiv:2602.14740, 2026."),
  ref("[4] L. Hammond et al., \"Multi-agent risks from advanced AI,\" Cooperative AI Foundation, Tech. Rep., arXiv:2502.14143, 2025."),
  ref("[5] R. Jervis, Perception and Misperception in International Politics. Princeton, NJ, USA: Princeton Univ. Press, 1976."),
  ref("[6] T. C. Schelling, The Strategy of Conflict. Cambridge, MA, USA: Harvard Univ. Press, 1960."),
  ref("[7] UK AI Security Institute, \"Inspect AI: Framework for large language model evaluations,\" 2024. [Online]. Available: https://inspect.aisi.org.uk"),
  ref("[8] E. Akata, L. Schulz, J. Coda-Forno, S. J. Oh, M. Bethge, and E. Schulz, \"Playing repeated games with large language models,\" arXiv:2305.16867, 2023."),
  ref("[9] R. Jervis, \"Cooperation under the security dilemma,\" World Politics, vol. 30, no. 2, pp. 167-214, 1978."),
  ref("[10] J. Wu and R. Axelrod, \"How to cope with noise in the iterated prisoner's dilemma,\" J. Conflict Resolution, vol. 39, no. 1, pp. 183-189, 1995."),
];

const body = children.flatMap((x) => (x instanceof Table ? [x, spacer()] : [x]));

const doc = new Document({
  creator: "Gleb Maksimov",
  title: TITLE,
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 280 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "F2-final-report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
