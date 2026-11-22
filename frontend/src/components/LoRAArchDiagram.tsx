export default function LoRAArchDiagram() {
  return (
    <section className="card">
      <h2>The architecture</h2>
      <p className="body">
        Each forward pass sends the input through two paths and adds their outputs.
        Only one of the two paths receives gradients.
      </p>
      <div className="arch-frame">
        <img src={`${import.meta.env.BASE_URL}lora-architecture.webp`}
             alt="LoRA architecture: input x feeds both the frozen pretrained weights W0 and a low-rank adapter path (A then B); the two outputs are summed to produce h" />
      </div>
      <p className="muted">
        h = W₀x + BAx. W₀ stays fixed; A and B are the only trained parameters, and
        their product is added to the output of W₀.
      </p>
    </section>
  );
}
