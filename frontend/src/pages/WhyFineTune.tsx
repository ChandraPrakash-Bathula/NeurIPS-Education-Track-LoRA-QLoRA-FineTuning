import type { Lab } from "../lib/registry";
import { ARCH } from "../lib/arch";
import { GPU_RATES, costUsd, money } from "../lib/cost";
import { size, duration } from "../lib/format";

export default function WhyFineTune({ lab, onNext }: { lab: Lab; onNext: () => void }) {
  const full = lab.byId.get("full_ft")!;
  const weightsGb = (ARCH.totalParams * 2) / 1e9; // bf16: 2 bytes per parameter

  return (
    <article className="page">
      <header className="page-head">
        <div className="eyebrow">Part 1</div>
        <h1>A model only knows what it was shown</h1>
        <p className="lede">
          A pre-trained model has seen a great deal of text, but not your data or
          your conventions. What was absent from its training data is absent from
          the model.
        </p>
      </header>

      <section className="card">
        <h2>The task and where it comes from</h2>
        <p className="body">
          Translating a question in English into a SQL query underlies most tools
          that let people query data in plain language. It also suits a lesson on
          fine-tuning, because a generated query either returns the correct rows or
          it does not. Every method can therefore be scored objectively.
        </p>
        <p className="body">
          Neither the model nor the dataset was built for this lesson. Both are
          publicly available, and every run starts from the same pair.
        </p>
        <div className="setup-grid">
          <div>
            <dt>Base model</dt>
            <dd>
              <a href="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct" target="_blank" rel="noreferrer">
                Qwen2.5-7B-Instruct
              </a>{" "}
              is a 7-billion-parameter instruction-tuned model from Alibaba's Qwen
              team, one size in the openly released Qwen2.5 family (0.5B to 72B). It
              already reads tabular data well, which this task depends on.
            </dd>
          </div>
          <div>
            <dt>Dataset</dt>
            <dd>
              <a href="https://huggingface.co/datasets/Salesforce/wikisql" target="_blank" rel="noreferrer">
                WikiSQL
              </a>{" "}
              is 80,654 hand-annotated question/SQL pairs over 24,241 Wikipedia
              tables, published by Salesforce Research (
              <a href="https://arxiv.org/abs/1709.00103" target="_blank" rel="noreferrer">
                Zhong, Xiong &amp; Socher, 2017
              </a>
              ). Every question on this site, including the 1,000 held out for
              evaluation, comes from this dataset.
            </dd>
          </div>
        </div>
      </section>

      <section className="card">
        <h2>What the model does not yet know</h2>
        <p className="body">
          Each question is answered against one table. Columns are named{" "}
          <code>col0</code>, <code>col1</code> and so on, and the table is always
          called <code>"table"</code>. These are conventions of this dataset, and no
          amount of general pre-training teaches a convention the model has never seen.
        </p>
        <div className="example-pair">
          <div>
            <div className="muted">a question</div>
            <p className="q">What position does the player who played for butler cc (ks) play?</p>
          </div>
          <div>
            <div className="muted">the answer we need</div>
            <code className="sql">SELECT col3 FROM "table" WHERE col5 = 'Butler CC (KS)'</code>
          </div>
        </div>
        <p className="body">
          Fine-tuning closes this gap by continuing to train the model on examples of
          the behaviour we want. Every run on this site trained on the same{" "}
          <code>{lab.dataset}</code> split for {lab.epochs} epochs, about{" "}
          {lab.trainSizeApprox.toLocaleString()} examples. The registry does not record
          the split size, so this figure is derived from the step count and batch size
          rather than measured.
        </p>
      </section>

      <section className="card">
        <h2>The direct approach: train every weight</h2>
        <p className="body">
          Full fine-tuning updates all {ARCH.totalParams.toLocaleString()} parameters.
          Each one needs a gradient, the optimiser keeps two running statistics per
          parameter, and activations must be stored for the backward pass.
        </p>

        <div className="mem-stack">
          <MemRow label="The weights themselves" detail={`${ARCH.totalParams.toLocaleString()} × 2 bytes (bf16)`} gb={weightsGb} max={full.peakMemoryGb} />
          <MemRow label="+ gradients, optimiser state, activations" detail="gradient checkpointing was enabled, trading extra compute for lower memory" gb={full.peakMemoryGb - weightsGb} max={full.peakMemoryGb} accent />
          <div className="mem-total">
            <span>Measured peak</span>
            <strong>{full.peakMemoryGb.toFixed(1)} GB</strong>
          </div>
        </div>

        <h3 className="sub-head">Which GPUs can run it</h3>
        <div className="gpu-fit">
          {GPU_RATES.map((g) => {
            const fits = full.peakMemoryGb <= g.memoryGb;
            return (
              <div key={g.id} className={`gpu${fits ? " fits" : " nope"}`}>
                <div className="gpu-name">{g.label}</div>
                <div className="gpu-verdict">
                  {fits ? `✓ fits (${g.memoryGb} GB)` : `✗ ${full.peakMemoryGb.toFixed(0)} GB won't fit in ${g.memoryGb}`}
                </div>
              </div>
            );
          })}
        </div>
        <p className="muted">
          Memory figures are measured. The runs themselves used an H200.
        </p>
      </section>

      <section className="card">
        <h2>What one full fine-tune cost</h2>
        <div className="kpi-row">
          <Kpi v={duration(full.trainingMinutes)} l="training time" />
          <Kpi v={`${full.peakMemoryGb.toFixed(1)} GB`} l="peak GPU memory" />
          <Kpi v={size(full.checkpointMb)} l="checkpoint, per task" />
          <Kpi v={money(costUsd(full.trainingMinutes, "h100"))} l="at $2.99/hr on an H100" />
        </div>
        <p className="body">
          The hourly rate is a typical on-demand rental price, not a measurement. The
          compute cost is modest. The larger cost is the{" "}
          <strong>{size(full.checkpointMb)} checkpoint</strong>, a complete copy of the
          model for a single task. Ten tasks require ten copies, or{" "}
          {size(full.checkpointMb * 10)} of storage, and switching tasks means loading a
          different set of weights.
        </p>
        <div className="callout">
          <strong>Can the model learn the new behaviour without updating all 7.62 billion weights?</strong>
          <span>LoRA, the subject of Part 2, is one answer.</span>
        </div>
        <button className="chip primary next-btn" onClick={onNext}>
          Continue to LoRA →
        </button>
      </section>
    </article>
  );
}

function MemRow({ label, detail, gb, max, accent }: {
  label: string; detail: string; gb: number; max: number; accent?: boolean;
}) {
  return (
    <div className="mem-row">
      <div className="mem-bar-wrap">
        <div className={`mem-bar${accent ? " accent" : ""}`} style={{ width: `${(gb / max) * 100}%` }} />
      </div>
      <div className="mem-meta">
        <span className="mem-label">{label}</span>
        <span className="mem-gb">{gb.toFixed(1)} GB</span>
      </div>
      <div className="muted">{detail}</div>
    </div>
  );
}

function Kpi({ v, l }: { v: string; l: string }) {
  return (
    <div className="stat">
      <div className="stat-v">{v}</div>
      <div className="stat-l">{l}</div>
    </div>
  );
}
