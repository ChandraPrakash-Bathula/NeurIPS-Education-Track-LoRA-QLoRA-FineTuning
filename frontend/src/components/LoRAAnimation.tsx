import { useEffect, useRef, useState } from "react";
import { ARCH, alphaFor, loraParams, denseParams, TARGET_MODULES } from "../lib/arch";
import { Matrix, Times, Plus, Arrow, ScaleBar } from "./Matrix";

const Q = TARGET_MODULES[0]; // q_proj, 3584 x 3584 -- the matrix we walk through

const STEPS = [
  {
    title: "One weight matrix",
    body: "The model contains about two hundred large weight matrices, seven in each of its 28 layers. This is one of them: the query projection of a single attention layer. Each cell holds a value learned during pre-training.",
  },
  {
    title: "Full fine-tuning updates all of it",
    body: "The direct way to teach the model something new is to continue training every one of these values. Each needs a gradient, and the Adam optimiser stores two further values per weight.",
  },
  {
    title: "LoRA freezes it instead",
    body: "LoRA rests on one assumption: the change that fine-tuning makes to a weight matrix has low intrinsic rank. If so, W itself never needs to be updated.",
  },
  {
    title: "Add two thin matrices",
    body: "B has as many rows as W and only r columns. A has r rows and as many columns as W. Only B and A are trained.",
  },
  {
    title: "Multiply them",
    body: "The product B × A has exactly the shape of W. Each cell of the result is the dot product of one row of B with one column of A.",
  },
  {
    title: "Same shape, far fewer parameters",
    body: "ΔW is as large as W but is generated from a small number of parameters, because it is constrained to rank r. This constraint is the source of the saving.",
  },
  {
    title: "Scale, then add",
    body: "The update is multiplied by alpha/r before it is added to W. This keeps the size of the update comparable when r changes.",
  },
  {
    title: "Merge, and inference costs nothing extra",
    body: "After training, W + (alpha/r)·BA can be stored as a single matrix of the original shape. The deployed model then has the same architecture and the same latency as the original.",
  },
] as const;

export default function LoRAAnimation({ rank }: { rank: number }) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sweep, setSweep] = useState(0);
  const raf = useRef<number>(0);

  // The multiply step animates a sweep; every other step is static.
  useEffect(() => {
    if (step !== 4) { setSweep(step > 4 ? 1 : 0); return; }
    setSweep(0);
    const t0 = performance.now();
    const tick = (t: number) => {
      const p = Math.min(1, (t - t0) / 1600);
      setSweep(p);
      if (p < 1) raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
  }, [step]);

  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      if (step >= STEPS.length - 1) setPlaying(false);
      else setStep((s) => s + 1);
    }, step === 4 ? 2600 : 2000);
    return () => clearTimeout(id);
  }, [playing, step]);

  const S = 150;
  const rW = Math.max(9, (rank / ARCH.hidden) * S);
  const dense = denseParams(Q);
  const lora = loraParams(Q, rank);
  const alpha = alphaFor(rank);

  const showFull = step === 1;
  const frozen = step >= 2;
  const showBA = step >= 3;
  const showDelta = step >= 4;
  const showMerge = step >= 6;

  return (
    <div className="card anim">
      <div className="card-head">
        <h2>{STEPS[step].title}</h2>
        <div className="sub">
          Step {step + 1} of {STEPS.length} · <code>q_proj</code>, layer 1 of {ARCH.layers}
        </div>
      </div>

      <div className="anim-stage">
        <svg viewBox="0 0 726 250" width="100%" role="img"
             aria-label={STEPS[step].title}>
          {/* ---- W ---- */}
          <Matrix
            x={70} y={45} rows={Q.out} cols={Q.in} scale={S}
            label="W"
            fill={showFull ? "var(--series-full)" : "var(--series-lora)"}
            frozen={frozen}
          />
          <text x={70 + S / 2} y={228} textAnchor="middle" fontSize="10.5"
                fill="var(--text-muted)">
            {showFull ? `${(dense / 1e6).toFixed(1)}M trainable` : frozen ? "0 trainable" : `${(dense / 1e6).toFixed(1)}M weights`}
          </text>

          {/* ---- B x A ---- */}
          {showBA && (
            <g className="fade-in">
              <Plus x={247} y={125} />
              <Matrix x={276} y={45} rows={Q.out} cols={rank} scale={S}
                      label="B" fill="var(--series-lora)" dims={false} />
              <text x={276 + rW / 2} y={212} textAnchor="middle" fontSize="9.5"
                    fill="var(--text-secondary)">{Q.out.toLocaleString()}×{rank}</text>
              <Times x={276 + rW + 22} y={125} />
              <Matrix x={276 + rW + 44} y={45 + S / 2 - Math.max(9, rW) / 2}
                      rows={rank} cols={Q.in} scale={S}
                      label="A" fill="var(--series-lora)" dims={false} />
              <text x={276 + rW + 44 + S / 2} y={212} textAnchor="middle" fontSize="9.5"
                    fill="var(--text-secondary)">{rank}×{Q.in.toLocaleString()}</text>
              <text x={276 + rW + 44 + S / 2} y={228} textAnchor="middle"
                    fontSize="10.5" fill="var(--text-muted)">
                {lora.toLocaleString()} trainable
              </text>
            </g>
          )}

          {/* ---- delta W ---- */}
          {showDelta && (
            <g className="fade-in">
              <Arrow x={276 + rW + 44 + S + 12} y={125} w={22} />
              <Matrix
                x={276 + rW + 44 + S + 74} y={45}
                rows={Q.out} cols={Q.in} scale={S}
                label={showMerge ? `W + ${(alpha / rank).toFixed(1)}·BA` : "ΔW = BA"}
                fill={showMerge ? "var(--series-full)" : "var(--series-lora)"}
                sweep={1 - sweep}
              />
            </g>
          )}
        </svg>
      </div>

      <p className="anim-body">{STEPS[step].body}</p>

      {step >= 3 && (
        <ScaleBar
          big={dense} small={lora}
          bigLabel="W" smallLabel={`B and A at r=${rank}`}
        />
      )}
      {step >= 3 && (
        <p className="muted anim-scale-note">
          B and A are drawn at a minimum visible width. At true scale, a rank-{rank}{" "}
          strip beside a matrix 3,584 wide would be narrower than a pixel. The bar above
          is drawn to scale.
        </p>
      )}

      <div className="anim-controls">
        <button className="chip" onClick={() => { setPlaying(false); setStep((s) => Math.max(0, s - 1)); }}
                disabled={step === 0}>← back</button>
        <button className="chip primary" onClick={() => setPlaying((p) => !p)}>
          {playing ? "pause" : step === STEPS.length - 1 ? "replay" : "play"}
        </button>
        <button className="chip" onClick={() => { setPlaying(false); setStep((s) => Math.min(STEPS.length - 1, s + 1)); }}
                disabled={step === STEPS.length - 1}>next →</button>
        <div className="dots">
          {STEPS.map((_, i) => (
            <button key={i} className={`dot${i === step ? " on" : ""}`}
                    aria-label={`step ${i + 1}`}
                    onClick={() => { setPlaying(false); setStep(i); }} />
          ))}
        </div>
      </div>
    </div>
  );
}
