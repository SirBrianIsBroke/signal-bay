import { useState } from 'react';
import { ProbabilityBars } from '../components/ProbabilityBars';
import { fixed, softmax } from '../math';
import { mount } from '../mount';
import { SiteHeader } from '../components/SiteHeader';

const words = ['battery', 'beacon', 'map'];
const target = 1;
const initialLogits = [0.8, 0.2, -0.4];

function CargoLab() {
  const [logits, setLogits] = useState(initialLogits);
  const [change, setChange] = useState('');
  const probabilities = softmax(logits);
  const loss = -Math.log(probabilities[target]);

  function takeStep() {
    const updated = logits.map((logit, index) =>
      logit - 0.4 * (probabilities[index] - Number(index === target)));
    setLogits(updated);
    setChange('Loss changed from ' + fixed(loss) + ' to ' + fixed(-Math.log(softmax(updated)[target])) + '.');
  }

  return <>
    <SiteHeader skipLabel="Skip to the lab" navLabel="Lab sections"><a href="./#course">Course</a><a href="#network">Network</a><a href="#run">Run it</a><a href="#experiment">Experiment</a></SiteHeader>

    <main className="wrap" id="main">
      <section className="hero lab-hero" aria-labelledby="lab-title">
        <div className="hero-copy">
          <h1 id="lab-title">Train the<br /><em>cargo log</em></h1>
          <p>Given two words from the ship’s log, can a neural network predict the next one? Build it from scratch with Python and NumPy, then rebuild the training step in TensorFlow.</p>
          <a className="button primary" href="#prediction">Make a prediction <span aria-hidden="true">↓</span></a>
        </div>
        <figure className="hero-art">
          <img src={import.meta.env.BASE_URL + "assets/workbench.webp"} width={1080} height={720} fetchPriority="high" alt="The pilot and robot lean over a microchip on their workbench." />
          <figcaption>“Let’s give it some examples.”</figcaption>
        </figure>
      </section>

      <section className="chapter lab-section" id="prediction" aria-labelledby="prediction-title">
        <header className="chapter-head"><span className="chapter-number" aria-label="Step 1">01</span><div>
          <h2 id="prediction-title">Start with one prediction</h2>
          <p>The log reads <strong>“pilot found …”</strong> and the actual next word is <strong>beacon</strong>. Predict what happens to the loss when you raise the beacon score.</p>
        </div></header>
        <div className="panel split">
          <div className="station">
            <h3>Change one logit</h3>
            <div className="slider-control">
              <label htmlFor="beacon-score">Beacon score</label><output id="score-value" htmlFor="beacon-score">{fixed(logits[target], 2)}</output>
              <input type="range" id="beacon-score" min={-3} max={Math.max(4, Math.ceil(logits[target]))} step={0.01} value={fixed(logits[target], 2)}
                onChange={(event) => {
                  const value = Number(event.target.value);
                  setLogits(logits.map((logit, index) => index === target ? value : logit));
                  setChange('');
                }} />
            </div>
            <p className="fine">Move the slider or let gradient descent update all three scores for this example.</p>
            <div className="choices train-controls">
              <button className="primary" id="logit-step" type="button" onClick={takeStep}>Apply one gradient step</button>
              <button id="logit-reset" type="button" onClick={() => { setLogits(initialLogits); setChange(''); }}>Reset</button>
            </div>
          </div>
          <div className="station readout">
            <h3>Softmax probabilities</h3>
            <ProbabilityBars id="lab-odds" label="Probabilities for the three possible next words"
              format={(probability) => fixed(probability * 100, 1) + '%'}
              entries={words.map((label, index) => ({ label, detail: 'z ' + fixed(logits[index], 2), probability: probabilities[index] }))}
            />
            <dl className="metrics">
              <div><dt>Loss −ln P(beacon)</dt><dd id="lab-loss">{fixed(loss)}</dd></div>
              <div><dt>Loss slope for beacon</dt><dd id="lab-gradient">{fixed(probabilities[target] - 1)}</dd></div>
            </dl>
            <p className="fine" id="step-change" role="status">{change}</p>
          </div>
        </div>
        <details className="notes">
          <summary>Derive the gradient <span>Softmax · cross-entropy · chain rule</span></summary>
          <div className="notes-body">
            <p>Softmax divides each exponentiated score by the sum of all exponentiated scores. Cross-entropy for one example is the negative log of the probability assigned to its actual word. Plug one equation into the other to get a loss expressed directly in scores.</p>
            <pre>{"pⱼ = exp(zⱼ) / Σₖ exp(zₖ)\nL = −ln(pᵧ) = ln(Σₖ exp(zₖ)) − zᵧ\n∂L/∂zⱼ = pⱼ − 1[j = y]"}</pre>
            <p>The derivative of the log-sum term is <code>pⱼ</code>. The derivative of <code>−zᵧ</code> is <code>−1</code> for the actual word and zero for the others. So gradient descent raises the actual word’s score and lowers the others. This panel updates the scores directly. In the Python model, the chain rule takes those gradients back through the layers to the weights.</p>
          </div>
        </details>
      </section>

      <section className="chapter lab-section" id="network" aria-labelledby="network-title">
        <header className="chapter-head"><span className="chapter-number" aria-label="Step 2">02</span><div>
          <h2 id="network-title">Build the neural network</h2>
          <p>A neural network is a stack of parameterized calculations. Each layer takes numbers in, combines them using learned weights, and passes new numbers to the next layer.</p>
        </div></header>
        <ol className="tensor-flow" aria-label="Shapes through the forward pass for one example">
          <li><strong>Token IDs</strong><code>[1, 2]</code><small>pilot, found</small></li>
          <li><strong>Embeddings</strong><code>2 × 4 → 8</code><small>Look up and join two vectors</small></li>
          <li><strong>Hidden layer</strong><code>8 → 8</code><small>Weighted sums, then tanh</small></li>
          <li><strong>Output layer</strong><code>8 → 3</code><small>One logit per possible word</small></li>
        </ol>
        <div className="notes-body network-explainer">
          <p>A neuron starts with <code>z = x₁w₁ + x₂w₂ + … + b</code>. In a dense layer, every neuron gets the same input vector and uses its own weights and bias. Matrix multiplication computes all their weighted sums together. The hidden layer applies <code>tanh</code> element by element, giving the network a nonlinear function it can learn.</p>
          <p>For a batch of <code>B</code> examples, the joined embeddings form <code>X [B, 8]</code>. With hidden weights <code>Wₕ [8, 8]</code> and output weights <code>Wₒ [8, 3]</code>, the forward pass is <code>H = tanh(X @ Wₕ + bₕ)</code>, then <code>Z = H @ Wₒ + bₒ</code>. In Python, <code>@</code> is matrix multiplication and <code>*</code> is elementwise multiplication for NumPy arrays.</p>
        </div>
        <div className="panel split code-pair">
          <div className="station">
            <h3>NumPy · write backpropagation</h3>
            <p className="fine">The output error is a matrix with one row per example. Multiplying by the transpose of the output weights sends the error back to the hidden neurons.</p>
            <pre>{"d_logits = (p - targets) / B\nd_out_w = hidden.T @ d_logits\nd_hidden = d_logits @ out_w.T\nd_hidden_pre = d_hidden * (1 - hidden**2)"}</pre>
          </div>
          <div className="station readout">
            <h3>TensorFlow · record the forward pass</h3>
            <p className="fine">The tape records operations on the variables. Ask it for the loss gradient with respect to each trainable parameter, then apply the same update.</p>
            <pre>{"with tf.GradientTape() as tape:\n    logits = forward_pass(weights, token_ids)\n    loss = cross_entropy(labels, logits)\ngrads = tape.gradient(loss, weights)"}</pre>
          </div>
        </div>
        <details className="notes">
          <summary>Trace the gradients to the embeddings</summary>
          <div className="notes-body">
            <p>Multiply the hidden-layer gradient by <code>Wₕ.T</code> to get the gradient for the joined embedding vectors. Split that vector back into two groups of four, then add each group to the gradient for its token’s row in the embedding table. The same token ID can appear in many examples, so its row collects all those contributions.</p>
            <p>To check a derivative, nudge one weight up and down by a tiny amount and measure how the loss changes. The program compares this finite-difference estimate with every manual gradient. The TensorFlow run also compares every automatic gradient with the NumPy result. <a href="https://www.tensorflow.org/guide/autodiff">TensorFlow’s automatic differentiation guide</a></p>
            <p>A Transformer language model also learns embeddings, transforms them into hidden representations, and scores the next token. Its attention layers can mix information from many positions in a context. This network joins the vectors for exactly two positions. <a href="./#attention">Explore the attention lab</a></p>
          </div>
        </details>
      </section>

      <section className="chapter lab-section" id="run" aria-labelledby="run-title">
        <header className="chapter-head"><span className="chapter-number" aria-label="Step 3">03</span><div>
          <h2 id="run-title">Train it in Python</h2>
          <p>The download contains the synthetic data, both training loops, and the evaluation code. Run the commands from the folder where you saved it.</p>
        </div></header>
        <div className="panel split code-pair">
          <div className="station">
            <a className="button primary" href={import.meta.env.BASE_URL + "labs/cargo_log.py"} download>Download cargo_log.py <span aria-hidden="true">↓</span></a>
            <h3 className="spaced-heading">Start with NumPy</h3>
            <pre>{"python3 -m venv .venv\nsource .venv/bin/activate\npython -m pip install numpy==2.2.6\npython cargo_log.py --check-gradients"}</pre>
          </div>
          <div className="station readout">
            <h3>Run the TensorFlow version</h3>
            <pre>{"python -m pip install tensorflow==2.21.0\npython cargo_log.py --backend tensorflow --check-gradients"}</pre>
            <p className="fine">These commands were tested on Apple silicon with Python 3.10. Use the official installation guide to check wheels for your machine. <a href="https://www.tensorflow.org/install/pip">TensorFlow installation</a></p>
          </div>
        </div>
        <details className="notes">
          <summary>Read the output</summary>
          <div className="notes-body">
            <p>The model trains on 80 labeled examples and is evaluated on 40 separate examples from the same four contexts. Cross-entropy measures how much probability the model gave the actual words. Accuracy checks only which word ranked first. Perplexity is <code>exp(cross_entropy)</code>. Lower cross-entropy and perplexity are better for the same evaluation set.</p>
            <p>The count baseline estimates next-word probabilities from the training frequencies for each context, with one extra count per word for smoothing. Run <code>python cargo_log.py --steps 0</code> to see what the network predicts with its initial weights.</p>
          </div>
        </details>
      </section>

      <section className="chapter lab-section" id="experiment" aria-labelledby="experiment-title">
        <header className="chapter-head"><span className="chapter-number" aria-label="Step 4">04</span><div>
          <h2 id="experiment-title">Run an ablation</h2>
          <p>Does the verb help the network predict the next word? An <strong>ablation</strong> removes a piece of information so you can measure its contribution.</p>
        </div></header>
        <div className="panel split code-pair">
          <div className="station">
            <h3>Change one thing</h3>
            <p className="fine">Predict what will happen to held-out loss, then rerun with every <code>checked</code> input replaced by <code>found</code>. Both runs use the same seed, number of steps, and target labels.</p>
            <pre>{"python cargo_log.py --seed 7\npython cargo_log.py --seed 7 --ablate-verb"}</pre>
          </div>
          <div className="station readout">
            <h3>Explain what you see</h3>
            <ol className="experiment-questions">
              <li>How much did held-out cross-entropy change?</li>
              <li>Did the neural model beat the count baseline? Use loss and accuracy to explain your answer.</li>
              <li>Repeat both commands with seed 19. Does the direction of the effect hold?</li>
            </ol>
          </div>
        </div>
        <details className="notes">
          <summary>Compare with the reference run</summary>
          <div className="notes-body">
            <p>With seed 7 and 300 steps, the neural model scored <strong>0.943</strong> held-out loss with both words and <strong>1.035</strong> with the verb removed. The count baseline scored <strong>0.899</strong> with both words. Both models achieved 65% accuracy with both words, but the count baseline assigned better probabilities on this set.</p>
            <p>There are only four contexts, all seen during training. This experiment tests whether the verb helps in those contexts. A stronger follow-up would use many more contexts and hold out entire context combinations to test whether the network can generalize to them.</p>
          </div>
        </details>
      </section>
      <footer className="site-footer choices"><a href="./#course">Back to the course map ↑</a><a className="button primary" href="transformer.html">Next: build a Transformer →</a></footer>
    </main>
  </>;
}

mount(<CargoLab />);
