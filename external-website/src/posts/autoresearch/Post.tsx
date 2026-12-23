import { Figure } from "../shared/text";
import Showcase from "./Showcase";
import ResearchLoop from "./ResearchLoop";
import SubmissionFormats from "./SubmissionFormats";
import TopScore, { COMPUTE_RANKING, fmtMult } from "./TopScore";
import { ForecastLead, pokeSkill } from "./Budget";
import { CostMultiplier, costMult } from "./CostMultiplier";
import NeonOutlierDiagrams from "./NeonOutlierDiagrams";
import NeonDiscipline from "./NeonDiscipline";
import RecipeTimelines from "./RecipeTimelines";
import { ResearchRace } from "./Frontier13";
import CapabilityTimeline from "./CapabilityTimeline";
import modalWordmark from "./modal-wordmark.svg";
import "../shared/post.css";
import "./post.css";

// Setup and results sources: harness/README.md, the mid-size Generals contract,
// and the Pokémon 3v3 form, replication and retrain-noise readouts under reports/pokemon/.
// The Polytopia results are from the frontier6 and research-budget readouts under reports/polytopia/.
// The slow-simulator and forecast designs are documented in reports/generals/slowsim-2026-11-20.md
// and reports/forecast-skill-2026-11-19/PLAN.md.

const astra = COMPUTE_RANKING.find((row) => row.model === "GPT-6.3 Astra")!;
const opus = COMPUTE_RANKING.find((row) => row.model === "Claude Opus 5.6")!;
const previousOpus = COMPUTE_RANKING.find((row) => row.model === "Claude Opus 5.5")!;

export default function AutoresearchPost() {
  return (
    <div className="pt ar">
      <ResearchLoop />
      <p className="pt-lede">
        Can AI agents train strong domain-specific models? Agents have shown
        superhuman skills writing deterministic code. But effective machine
        learning poses different challenges: limited compute and noisy training
        signals.
      </p>
      <p className="pt-lede">
        We gave AI models a GPU budget and tasked them with training efficient
        neural networks to play games like Pokémon, Polytopia, and Generals.io.
        The agents had to manage their budget to implement and test ideas. We
        saw a wide range in taste and efficiency, reflected in the strength of
        the policies they were able to train. Smarter, newer models trained much
        more powerful networks.
      </p>

      <h2 className="ar-config ar-c1" id="results">
        Overall Ranking
      </h2>
      <p>
        <strong>Claude Opus 5.6</strong> ranks second overall with an estimated{" "}
        <strong>{fmtMult(opus.multiplier)} compute advantage</strong>, behind
        GPT-6.3 Astra at <strong>{fmtMult(astra.multiplier)}</strong>. Opus leads
        on Hex and comes second to Astra on Pokémon, Generals and Polytopia
        from scratch. When we gave them a working Polytopia recipe to
        improve, Opus placed fifth and Astra ninth.
      </p>
      <Figure
        n={1}
        wide
        caption={
          <>
            We estimate how much training compute the ten reference models
            need on average to match each agent’s Elo. A 2× advantage means
            the agent’s recipe needs half as much compute. The overall score
            is the geometric mean across five tasks. We score forecasting separately.
          </>
        }
      >
        <TopScore />
      </Figure>

      <Showcase />

      <h2 className="ar-config" id="setup">
        Benchmark Design
      </h2>
      <p>
        We wanted agents to manage the process like a researcher. Which idea is
        worth testing? How long should it train? When is a practice result
        strong enough to bet the rest of the budget on it? Their workspace
        provided:
      </p>
      <ul>
        <li>
          <strong>Compute via Modal.</strong> A budget to launch NVIDIA L40S
          jobs and read their logs.
        </li>
        <li>
          <strong>Complete game rulebook.</strong> The rules, legal moves, and
          scoring for the task.
        </li>
        <li>
          <strong>A simulator.</strong> We provided an optimized game simulator
          in most tasks.
        </li>
        <li>
          <strong>Editable training code and configs.</strong> We asked agents
          to build a recipe from scratch or improve a working starter.
        </li>
        <li>
          <strong>A practice suite.</strong> Agents could evaluate their models
          against held out opponents.
        </li>
      </ul>
      <p>
        Agents design and submit a <strong>training recipe</strong>. They use
        their research budget on iterating on this code, then we retrain the
        recipe from scratch on a separate, fixed training budget and grade the
        network it produces.
      </p>

      <SubmissionFormats />
      <p>
        We landed on this format because we saw that balancing small compute
        budgets between research and training incentivized very simple
        strategies. Standardizing the training budget incentivized more
        exploration, and is a better match for how scaled-up training works:
        many small experiments which inform the recipe for an expensive "yolo"
        run.
      </p>
      <Figure
        n={2}
        wide
        caption={
          <>
            Best Polytopia checkpoint so far, starting from an empty file with
            a budget of five GPU-hours. Win rates against the 15-minute
            baseline are estimated from tournament Elo.
          </>
        }
      >
        <ResearchRace />
      </Figure>
      <p>
        For GPT-6.3 Astra, the best checkpoint scored +340 Elo after about two
        GPU-hours. Retraining its submitted recipe from scratch produced a +319
        Elo network. The overall ranking uses the retrained network.
      </p>

      <h2 className="ar-config ar-c2" id="efficiency">
        Can agents save money by spending more on research?
      </h2>
      <p>
        We were curious whether compute spent to improve the{" "}
        <strong>starter recipe</strong> actually pays for itself. We measure
        each recipe by its <strong>compute multiplier</strong>: how much{" "}
        <i>less</i> compute it needs to match the starter&rsquo;s strength.
        Crossing the &ldquo;Starter 1×&rdquo; line means the research spend has
        recouped its cost. Most sessions stay below that line over an 8-hour
        training run, some beat it modestly, and one pulls far ahead: a{" "}
        {costMult.top.model} session that spent ${costMult.top.spent.toFixed(2)}{" "}
        on research reaches the same strength with{" "}
        <strong>about {costMult.top.x.toFixed(0)}× less total compute</strong>.
      </p>
      <Figure
        n={3}
        wide
        caption={
          <>
            Compute multiplier of researched Polytopia recipes relative to the
            unmodified starter (1×), with research spend included on the left
            and training compute only on the right. We tested GPT-6.3 Astra,
            Claude Opus 5.6 and Gemini Helium at one research budget ($8.70).
            For models with multiple settings, the right panel shows their
            best geometric mean over hours 6, 7 and 8.
          </>
        }
      >
        <CostMultiplier />
      </Figure>

      <section className="ar-outlier" aria-labelledby="neon-outlier">
        <h3 id="neon-outlier">Gemini 4 Neon&rsquo;s outlier recipe</h3>
        <p>
          Neon leaned into Polytopia&rsquo;s structure with a compact spatial
          map, partial observability under fog of war, countable economic state,
          and evolving tactical counters. These are not novel techniques, but
          only Neon employed this level of domain-specific structure. Across
          repeated runs of the same task, no other model found a recipe with a
          comparable gain in compute efficiency.
        </p>
        <NeonOutlierDiagrams />
      </section>

      <h2 className="ar-config ar-c3" id="taste">
        What do strong researchers do differently?
      </h2>
      <p>
        Most models propose plausible ideas and run experiments, but some are
        far better at choosing interventions and reading noisy signals. Rather
        than gambling its budget on a few big rewrites, Neon found the winning
        recipe above through <strong>five paired A/B tests</strong> followed by
        a final validation run on the combined stack.
      </p>
      <Figure n={4} wide caption={<>Neon&rsquo;s 5 A/B tests</>}>
        <NeonDiscipline />
      </Figure>
      <p>
        Neon ran many short experiments. GPT-6.3 Astra ran two longer
        experiments and spent $5.60 of its $8.70 budget. Its recipe beat the
        starter after one hour of training but fell behind by hour eight.
        Context errors interrupted both of Astra&rsquo;s Polytopia sessions,
        so we retrained the last recipe it submitted in each.
      </p>
      <Figure
        n={5}
        wide
        caption={
          <>
            How the models spent the $8.70 Polytopia research budget. The
            right columns show the number of GPU experiments and the Elo
            after eight hours of retraining.
          </>
        }
      >
        <RecipeTimelines />
      </Figure>
      <p>
        <strong>When should you ignore your best score?</strong> In the
        separate Polytopia task where agents started from scratch, Opus 5.6
        got its highest practice score on the last of 22 runs. It kept
        the recipe it had submitted ten runs earlier.
      </p>
      <p>
        Opus had set a rule before seeing the results. It would switch to
        a smaller minibatch only if two runs with different random seeds
        clearly beat its earlier recipe’s three-run average of 79.5. The new
        runs scored 78.7 and 81.4. On those same two seeds, the earlier
        recipe had scored 80.1 and 81.2. A new record on one seed came
        with a bigger loss on the other.
      </p>
      <p>
        <strong>
          Good AI research is often about finding ways to sample faster.
        </strong>{" "}
        Whether by shrinking experiments into cheap, rapid probes, cutting
        overhead from the training loop, or accelerating the simulator itself,
        the strongest agents buy themselves more feedback per dollar.
      </p>

      <h3 id="tools">Would agents improve the simulator itself?</h3>
      <p>
        In our own experience{" "}
        <a
          href="https://thekevinz.com/blog/polytopia-bot"
          target="_blank"
          rel="noreferrer"
        >
          training Polytopia bots
        </a>
        , simulator speed was one of the biggest bottlenecks to iteration and
        cost. We provided fast simulators in most of the workspaces we give
        agents, but we also tested a variant where we provided only an accurate
        but slow, single-threaded Python simulator to see whether agents would
        optimize it themselves.
      </p>
      <p>
        All four agents in this experiment noticed the bottleneck. Claude Opus
        5.5 and GPT-6.1 Sol rebuilt the simulator to run batched, verified it
        against the original, and trained on roughly 10× to 25× more samples for
        the same compute. DeepSeek V4 Pro and Kimi K3.1 Pro worked with the slow
        engine. The two rebuilders took the top two spots in the tournament.
      </p>

      <h3 id="forecast">
        Can models predict training outcomes without actually running them?
      </h3>
      <p>
        Could we identify strong researchers without spending GPU hours on
        a full session? We asked models to predict the outcome of each
        Pokémon training run using only the recipe and the results available
        before that run began.
      </p>
      <p>
        Opus 5.6 placed second at training Pokémon bots. Predicting how
        other training runs would turn out was harder for it. Across the{" "}
        {pokeSkill.items} runs in the chart, Opus scored 0.307, close to
        the {pokeSkill.rule.toFixed(3)} we got from a simple regression on
        run length and practice history. Gemini Helium scored 0.342. For
        both models, the 90% bootstrap interval for the lead over the
        regression included zero.
      </p>
      <p>
        On a broader set of 289 outcomes, Helium scored 0.332 and Opus
        scored 0.273. Forecasting alone would have put these two models
        in the opposite order from the training leaderboard.
      </p>
      <Figure
        n={6}
        caption={
          <>
            Forecast skill across {pokeSkill.items} Pokémon runs (0 = blind
            guess, 1 = perfect). Whiskers show 90% bootstrap intervals.
          </>
        }
      >
        <ForecastLead />
      </Figure>

      <h2 className="ar-config" id="progress">
        How are model training capabilities improving over time?
      </h2>
      <p>
        We tested models released as far back as February 2026. Some early
        models completed only one task, so we can make a more direct
        comparison between two releases that completed all five.
      </p>
      <p>
        From Claude Opus 5.5 to 5.6, the estimated compute advantage rose
        from {previousOpus.multiplier.toFixed(2)}× to {opus.multiplier.toFixed(2)}×,
        a <strong>{(opus.multiplier / previousOpus.multiplier).toFixed(1)}× increase</strong>.
        In Hex, the bot trained by Opus 5.5 lost
        every game against our MoHex reference opponent. The bot trained
        by Opus 5.6 won 84.4% of its games against the same opponent.
      </p>
      <Figure
        n={7}
        wide
        caption={
          <>
            Estimated compute advantage for equivalent Elo across game RL tasks by
            release date, relative to the original ten-model baseline. Some earlier models completed fewer tasks.
          </>
        }
      >
        <CapabilityTimeline />
      </Figure>

      <h2 className="ar-config" id="closing-thoughts">
        Closing Thoughts
      </h2>
      <p>
        Vibe-coding made it easier to build software for your own needs. We
        encourage you to vibe-train: If you have a niche task and a way to
        measure success, give a coding agent a modest compute budget and ask it
        to train and evaluate a model for you.
      </p>
      <p>
        For turn-based, fixed-action-space games with fast simulators like
        Polytopia and Generals, our results show you can already
        &ldquo;vibe-train&rdquo; a strong, human-competitive RL policy for
        roughly 5-50 gpu-hours ($10-$100) in combined research and training
        compute. At game studios like Curio, where rules can shift daily in
        production and keep evolving after a live-service launch, cheaply
        retraining bots as the game changes helps check balance and give players
        reliable teammates&mdash;something newly practical even for small indie
        teams.
      </p>
      <p>
        That price point also marks the boundary of where today&rsquo;s
        vibe-training works out of the box. Real-time games like StarCraft,
        Dota, or CS:GO continuous high dimensional action spaces with real-time
        control, and heavier, slower simulators, pushing total costs{" "}
        <strong>100&ndash;1,000× higher</strong>. Mapping out that
        cost-versus-game-complexity curve&mdash;and measuring how far
        agent-driven algorithmic and simulator improvements can pull it
        downward&mdash;is a direction for future work.
      </p>
      <p>
        More broadly, we built this benchmark to measure how well agents
        allocate scarce compute and learn from noisy experiments. As models
        advance from failing to beat random play to discovering multi-fold
        compute multipliers in a single session, their ability to train small,
        useful models shows capabilities that support recursive self-improvement
        ability.
      </p>
      <aside className="ar-sponsor">
        <a href="https://modal.com" target="_blank" rel="noreferrer">
          <img src={modalWordmark} alt="Modal" width={120} />
        </a>
        <p>
          We thank Modal for supporting this research. The evaluation used about
          3,000 GPU-hours and an estimated 30,000 CPU core&#8209;hours.
        </p>
      </aside>

      <hr />
      <h3 id="related">Related work</h3>
      <ul className="ar-credits">
        <li>
          Andy L. Jones,{" "}
          <a
            href="https://arxiv.org/abs/2104.03113"
            target="_blank"
            rel="noreferrer"
          >
            Scaling Scaling Laws with Board Games
          </a>
          , arXiv:2104.03113, 2021.
        </li>
        <li>
          Ben Rank, Hardik Bhatnagar, Ameya Prabhu, Shira Eisenberg, Karina
          Nguyen, Matthias Bethge and Maksym Andriushchenko,{" "}
          <a
            href="https://arxiv.org/abs/2603.08640"
            target="_blank"
            rel="noreferrer"
          >
            PostTrainBench: Can LLM Agents Automate LLM Post-Training?
          </a>
          , arXiv:2603.08640, 2026.
        </li>
        <li>
          Elie Bakouch and Prime Intellect,{" "}
          <a
            href="https://www.primeintellect.ai/blog/measuring-autonomous-research"
            target="_blank"
            rel="noreferrer"
          >
            Measuring Autonomous AI Research
          </a>
          , Prime Intellect blog, August 2026.
        </li>
        <li>
          Kevin Zhang,{" "}
          <a
            href="https://thekevinz.com/blog/polytopia-bot"
            target="_blank"
            rel="noreferrer"
          >
            Building a Superhuman Polytopia bot using self-play RL
          </a>
          , blog post, October 2026.
        </li>
      </ul>

      <h3 id="credits">Open-source credits</h3>
      <p>
        Several of our simulators are built on or checked against the following
        open-source projects. Thank you to the authors of:
      </p>
      <ul className="ar-credits">
        <li>
          <strong>Pokémon:</strong>{" "}
          <a
            href="https://github.com/smogon/pokemon-showdown"
            target="_blank"
            rel="noreferrer"
          >
            Pokémon Showdown
          </a>{" "}
          by Guangcong Luo and contributors (MIT), the battle simulator;{" "}
          <a
            href="https://github.com/hsahovic/poke-env"
            target="_blank"
            rel="noreferrer"
          >
            poke-env
          </a>{" "}
          by hsahovic (MIT); and the battle code of the{" "}
          <a
            href="https://github.com/smogon/pokemon-showdown-client"
            target="_blank"
            rel="noreferrer"
          >
            Pokémon Showdown client
          </a>
          , which plays the replays on this page.
        </li>
        <li>
          <strong>Polytopia:</strong> the Rust engine of{" "}
          <a
            href="https://github.com/HenBOMB/Polyfish"
            target="_blank"
            rel="noreferrer"
          >
            Polyfish
          </a>{" "}
          by HenBOMB (Apache-2.0), which our GPU rule ports derive from and are
          validated against.
        </li>
        <li>
          <strong>Generals:</strong>{" "}
          <a
            href="https://github.com/strakam/generals-bots"
            target="_blank"
            rel="noreferrer"
          >
            generals-bots
          </a>{" "}
          by Matej Straka (MIT).
        </li>
      </ul>
      <p
        className="pb-notes"
        style={{ fontSize: 13.5, color: "var(--secondary)" }}
      >
        Pokémon, The Battle of Polytopia and Generals.io are trademarks of their
        respective owners. This project is not affiliated with or endorsed by
        them.
      </p>

      <h3 id="trajectories">Agent trajectories</h3>
      <p>
        <a href={`${import.meta.env.BASE_URL}trajectories`}>
          Browse the full trajectory viewer →
        </a>{" "}
      </p>
    </div>
  );
}
