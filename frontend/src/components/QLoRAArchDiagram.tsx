export default function QLoRAArchDiagram() {
  return (
    <section className="card">
      <h2>The architecture</h2>
      <p className="body">
        QLoRA keeps the two paths of LoRA with one change: the frozen weights are
        stored in 4 bits. As before, only the low-rank adapters are trained.
      </p>
      <div className="arch-frame">
        <img src={`${import.meta.env.BASE_URL}qlora-architecture.webp`}
             alt="QLoRA architecture: input x feeds both the 4-bit quantised weights Wq and a low-rank adapter path (A then B); the two outputs are summed to produce h" />
      </div>
      <p className="muted">
        The computation is the same as in LoRA; only the storage of the frozen weights
        differs. The adapters remain in bf16 because they are the part being trained.
      </p>
    </section>
  );
}
