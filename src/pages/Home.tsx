import { useEffect, useState } from 'react';
import { ProbabilityBars } from '../components/ProbabilityBars';
import { decode, encode, nextTokens, vocabulary } from '../cargoTokens';
import { forward, hardwareStages, initialNetwork, labelFor, trainStep, trainingSet, weightedSum } from '../hatchNetwork';
import { dot, fixed, percent, softmax, vector } from '../math';
import { mount } from '../mount';
import { SiteHeader } from '../components/SiteHeader';

const startTraining = () => ({
  model: initialNetwork(),
  steps: 0,
  lastUpdate: null as ReturnType<typeof trainStep>['lastUpdate'] | null,
});
const attentionTokens = [
  { label: 'battery', key: [2, 0.2], value: [1, 0.1] },
  { label: 'beacon', key: [0.3, 2], value: [0.15, 1] },
];
const queries = { power: [2, 0], navigation: [0, 2] };

function Home() {
  const [character, setCharacter] = useState<'robot' | 'pilot'>('robot');
  const [continuation, setContinuation] = useState<number[]>([]);
  const [showIds, setShowIds] = useState(false);
  const [tokenChanged, setTokenChanged] = useState(false);
  const prompt = encode('The ' + character + ' found a');
  const prefix = [...prompt, ...continuation];
  const distribution = nextTokens(prefix);
  const done = distribution.length === 0;

  function chooseCharacter(next: typeof character) {
    if (next === character) return;
    setCharacter(next);
    setContinuation([]);
    setTokenChanged(true);
  }

  function sampleToken() {
    if (done) {
      setContinuation([]);
    } else {
      let draw = Math.random();
      const sampled = distribution.find(({ probability }) => {
        draw -= probability;
        return draw < 0;
      }) ?? distribution[distribution.length - 1];
      setContinuation([...continuation, sampled.id]);
    }
    setTokenChanged(true);
  }

  const [power, setPower] = useState(true);
  const [latch, setLatch] = useState(true);
  const [training, setTraining] = useState(startTraining);
  const [trainingChanged, setTrainingChanged] = useState(false);
  const { model, steps, lastUpdate } = training;
  const x = [Number(power), Number(latch)];
  const { z, h, logit, p } = forward(model, x);
  const results = trainingSet.map((example) => ({ ...example, ...forward(model, example.x) }));
  const averageLoss = results.reduce((sum, { logit: score, y }) =>
    sum + Math.max(score, 0) - score * y + Math.log1p(Math.exp(-Math.abs(score))), 0) / results.length;
  const correct = results.filter((result) => Number(result.p >= 0.5) === result.y).length;

  function train(count: number) {
    setTraining((current) => {
      let updated = current;
      for (let i = 0; i < count; i++) {
        updated = { ...trainStep(updated.model), steps: updated.steps + 1 };
      }
      return updated;
    });
    setTrainingChanged(true);
  }

  const forwardMath = [
    ...model.hidden.map(({ w, b }, index) => 'z' + (index + 1) + ' = ' + weightedSum(w, x, b) + ' ≈ ' + fixed(z[index])),
    'h = tanh(z) ≈ ' + vector(h),
    'logit = ' + weightedSum(model.output.w, h, model.output.b) + ' ≈ ' + fixed(logit),
    'P(open) = sigmoid(logit) ≈ ' + percent(p),
  ].join('\n');
  const updateMath = lastUpdate
    ? 'Step ' + steps + '\nFirst input weight of hidden neuron 1\n' + fixed(lastUpdate.previous, 6)
      + ' − 0.4 × (' + fixed(lastUpdate.gradient, 6) + ') ≈ ' + fixed(lastUpdate.current, 6)
    : 'Train one step to see a weight update.';

  const [queryMode, setQueryMode] = useState<keyof typeof queries>('power');
  const query = queries[queryMode];
  const scores = attentionTokens.map(({ key }) => dot(query, key) / Math.sqrt(key.length));
  const weights = softmax(scores);
  const mix = attentionTokens[0].value.map((_, index) =>
    attentionTokens.reduce((sum, token, j) => sum + weights[j] * token.value[index], 0));
  const attentionMath = [
    ...attentionTokens.map(({ label, key }, index) =>
      label + ' score = ' + vector(query) + ' · ' + vector(key) + ' ÷ √2 ≈ ' + fixed(scores[index])),
    'weights = softmax(scores) ≈ ' + vector(weights),
    'mix = ' + weights.map((weight, index) => fixed(weight) + ' × ' + vector(attentionTokens[index].value)).join(' + '),
    '    ≈ ' + vector(mix),
  ].join('\n');

  const [hardwareStage, setHardwareStage] = useState(0);
  const stage = hardwareStages(model, x)[hardwareStage];
  const [hash, setHash] = useState(location.hash);

  useEffect(() => {
    const syncHash = () => setHash(location.hash);
    window.addEventListener('hashchange', syncHash);
    return () => window.removeEventListener('hashchange', syncHash);
  }, []);
  return <>
    <SiteHeader skipLabel="Skip to the lesson" navLabel="Chapters" home="#top"><a href="learn.html">Guided start</a><a href="#course" aria-current={hash === "#course" ? "location" : undefined}>Course map</a><a href="lab.html">Python lab</a></SiteHeader>
    <main className="wrap" id="main">
      <section className="hero" aria-labelledby="hero-title">
        <div className="hero-copy">
          <h1 id="hero-title">Inside the<br />language <em>machine</em></h1>
          <p>Already know how to code? Start with two sensor readings and one prediction. Follow the manga from your first neuron to a language model you train in Python.</p>
          <a className="button primary" href="learn.html">Start Foundations <span aria-hidden="true">→</span></a>
        </div>
        <figure className="hero-art">
          <img src={import.meta.env.BASE_URL + "assets/cargo-hatch.webp"} width={1344} height={756} fetchPriority="high" alt="A teal-eyed robot and a shuttle pilot peer into a glowing cargo hatch." />
          <figcaption>“Let’s see what’s inside.”</figcaption>
        </figure>
      </section>

      <section className="chapter course" id="course" aria-labelledby="course-title">
        <div className="course-intro">
          <h2 id="course-title">The course map</h2>
          <p>Start with the eight guided scenes. Then use the labs to practice the same ideas with bigger models and work toward a Transformer you can train, evaluate, and serve.</p>
        </div>
        <ol className="course-map">
          <li><h3>Foundations · Start here</h3><p>Calculate one prediction, see how a weight learns, and run your first neuron in plain Python. Each scene gives you an example, a question, and feedback.</p><a href="learn.html">Begin or resume Foundations →</a></li>
          <li><h3>Neural networks</h3><p>Practice with two layers. Follow the values through the network and inspect how backpropagation changes a weight.</p><a href="#training">Train the hatch →</a></li>
          <li><h3>A language model in Python</h3><p>Build a small neural net with NumPy, match its gradients with TensorFlow, and compare the trained model with a counting baseline.</p><a href="lab.html">Run the Python lab →</a></li>
          <li><h3>Transformers and LLMs</h3><p>Inspect a causal mask and trace one decoder block. Train a small Transformer in TensorFlow and check what it learned on new logs.</p><a href="transformer.html">Build a Transformer →</a></li>
          <li><h3>AI engineering</h3><p>Trace inference through the runtime and GPU. Then package a model behind an API, measure latency and memory, and learn batching, caching, and quantization.</p><a href="#silicon">Follow a GPU calculation →</a></li>
          <li><h3>AI research</h3><p>Form a hypothesis, choose baselines and held-out data, vary one factor, and report results across seeds. Work toward reproducing a small result from a paper.</p><a href="lab.html#experiment">Run your first ablation →</a></li>
        </ol>
      </section>

      <section id="tokens" className="chapter" aria-labelledby="tokens-title">
        <header className="chapter-head">
          <span className="chapter-number" aria-label="Chapter 1">01</span>
          <div><h2 id="tokens-title">What’s in the hatch?</h2><p>Change who opens it. Which continuation gets more likely?</p></div>
        </header>
        <div className="panel split token-lab">
          <div className="station token-story">
            <div className="choices" role="group" aria-label="Character in the prompt">
              <button type="button" data-character="robot" aria-pressed={character === "robot"} onClick={() => chooseCharacter("robot")}>Robot</button>
              <button type="button" data-character="pilot" aria-pressed={character === "pilot"} onClick={() => chooseCharacter("pilot")}>Pilot</button>
            </div>
            <p className="speech" id="story-line" aria-live="polite">{decode(prompt)}<strong>{decode(continuation)}</strong>{done ? '' : ' …'}</p>
            <label className="check"><input id="show-ids" type="checkbox" checked={showIds} onChange={(event) => setShowIds(event.target.checked)} /> Show token IDs</label>
            <ul className="token-list" id="token-ids" aria-label="Text chunks and token IDs" hidden={!showIds}>
              {prefix.map((id, index) => <li key={index}><code>{vocabulary[id].replace(/^ /, '␣')}</code><small>ID {id}</small></li>)}
            </ul>
          </div>
          <div className="station readout">
            <h3 id="odds-title">{done ? "Scene complete" : "Next token"}</h3>
            <ProbabilityBars id="token-odds" label="Next-token probabilities" entries={distribution} />
            <p id="token-status" className="sr-only" aria-live="polite">
              {tokenChanged && (done ? 'Scene complete.' : 'Next-token probabilities. ' + distribution.map((entry) => entry.label + ' ' + percent(entry.probability)).join(', '))}
            </p>
            <button type="button" className="primary" id="sample" onClick={sampleToken}>{done ? "Replay scene" : "Sample a token"}</button>
          </div>
        </div>
        <details className="notes">
          <summary>Under the hood <span>Token IDs · probability · decoding</span></summary>
          <div className="notes-body">
            <p><strong>Tokenize.</strong> A tokenizer breaks text into chunks and looks up each chunk’s integer ID. This toy vocabulary uses space-delimited pieces. The ␣ mark shows a leading space. Real tokenizers can split a word into multiple pieces. An LLM uses each ID to look up a learned vector called an <strong>embedding</strong>.</p>
            <p><strong>Score the next token.</strong> This toy model counts continuations in 16 example lines. If <code>battery</code> follows the current prompt 5 out of 8 times, its probability is 62.5%. A neural language model produces scores called <strong>logits</strong>. Softmax turns those scores into probabilities.</p>
            <p><strong>Try it in Python.</strong> These are the eight continuations for the robot’s prompt. A dictionary keeps one count per word, and a loop adds one every time a word appears.</p>
            <pre>{"continuations = [\"battery\"] * 5 + [\"beacon\"] * 2 + [\"map\"]\ncounts = {}\nfor word in continuations:\n    counts[word] = counts.get(word, 0) + 1\nfor word, count in counts.items():\n    print(word, count / len(continuations))"}</pre>
            <p><strong>Sample and repeat.</strong> Each sampled token joins the prompt before the next prediction. The tokenizer’s decoder maps output IDs back to text. This scene stops after two draws. <a href="https://huggingface.co/docs/transformers/en/tasks/language_modeling">Causal language modeling</a></p>
          </div>
        </details>
      </section>

      <section id="training" className="chapter" aria-labelledby="training-title">
        <header className="chapter-head">
          <span className="chapter-number" aria-label="Chapter 2">02</span>
          <div><h2 id="training-title">Teach the hatch</h2><p>The hatch opens when it has power and the latch is released. Can a network learn that from four examples?</p><p className="fine">For a worked example with one neuron, <a href="learn.html#weights">start in Foundations</a>.</p></div>
        </header>
        <div className="panel split">
          <div className="station">
            <h3>Pick a training example</h3>
            <div className="checks" role="group" aria-label="Hatch inputs">
              <label className="check"><input id="power" type="checkbox" checked={power} onChange={(event) => { setPower(event.target.checked); setTrainingChanged(true); }} /> Power present</label>
              <label className="check"><input id="latch" type="checkbox" checked={latch} onChange={(event) => { setLatch(event.target.checked); setTrainingChanged(true); }} /> Latch released</label>
            </div>
            <div className="network" aria-label="Live activations through the network">
              <div className="network-layer"><span>Input</span><code id="net-input">{vector(x)}</code></div>
              <span className="flow-arrow" aria-hidden="true">→</span>
              <div className="network-layer"><span>Hidden</span><code id="net-hidden">{vector(h)}</code></div>
              <span className="flow-arrow" aria-hidden="true">→</span>
              <div className="network-layer"><span>Output</span><code id="net-output">{percent(p)}</code></div>
            </div>
            <p className="target">Actual hatch state <strong id="net-label">{labelFor(x[0] * x[1])}</strong></p>
            <div className="choices train-controls" role="group" aria-label="Training controls">
              <button className="primary" type="button" data-steps="1" onClick={() => train(1)}>Train 1 step</button>
              <button type="button" data-steps="20" onClick={() => train(20)}>Train 20</button>
              <button type="button" id="train-reset" onClick={() => { setTraining(startTraining()); setTrainingChanged(true); }}>Reset</button>
            </div>
          </div>
          <div className="station readout">
            <h3>Training log</h3>
            <dl className="metrics">
              <div><dt>Steps</dt><dd id="step-count">{steps}</dd></div>
              <div><dt>Average loss</dt><dd id="net-loss">{fixed(averageLoss)}</dd></div>
              <div><dt>Examples correct</dt><dd id="net-accuracy">{correct + " / " + results.length}</dd></div>
            </dl>
            <table className="training-table">
              <caption>Predictions on all four examples</caption>
              <thead><tr><th scope="col">Power</th><th scope="col">Latch</th><th scope="col">Actual</th><th scope="col">P(open)</th></tr></thead>
              <tbody id="training-examples">
                {results.map((result) => <tr key={result.x.join()} data-current={result.x.every((value, index) => value === x[index]) ? '' : undefined}>
                  <td>{result.x[0]}</td><td>{result.x[1]}</td><td>{labelFor(result.y)}</td><td>{percent(result.p)}</td>
                </tr>)}
              </tbody>
            </table>
            <p id="train-status" className="sr-only" aria-live="polite">
              {trainingChanged && ('Step ' + steps + '. Average loss ' + fixed(averageLoss) + '. Selected example: ' + percent(p) + ' chance of opening.')}
            </p>
          </div>
        </div>
        <details className="notes">
          <summary>Under the hood <span>Weights · activation · backpropagation</span></summary>
          <div className="notes-body">
            <p><strong>Forward pass.</strong> Each hidden neuron takes a weighted sum of the two inputs, adds its own bias, then applies <code>tanh</code>, which bends the response and keeps it between −1 and 1. The output neuron takes a weighted sum of both hidden activations and applies a sigmoid to get a probability.</p>
            <pre id="forward-math" aria-label="Current forward pass calculations">{forwardMath}</pre>
            <p><strong>Loss.</strong> Binary cross-entropy measures the penalty for the probability assigned to the actual label. For an open hatch, the loss is <code>−ln(p)</code>. For a closed hatch, it is <code>−ln(1 − p)</code>. The log makes confident mistakes cost more.</p>
            <p><strong>Backpropagation.</strong> The derivative of this loss with respect to the output’s raw score is <code>p − y</code>. The chain rule carries that error signal through the output weights and through each <code>tanh</code> derivative <code>1 − h²</code>. The resulting gradients tell us which direction each parameter should move.</p>
            <p><strong>Gradient descent.</strong> Each step averages the gradients across all four examples, then subtracts <code>0.4 × gradient</code> from each weight and bias. The controls above choose the example you inspect. Each training step still uses all four.</p>
            <pre id="update-math" aria-label="Latest gradient descent update">{updateMath}</pre>
            <p>The table checks the same four examples used to train. With real data, measure generalization on held-out examples. During ordinary inference, the trained weights stay fixed.</p>
          </div>
        </details>
      </section>

      <section id="attention" className="chapter" aria-labelledby="attention-title">
        <header className="chapter-head">
          <span className="chapter-number" aria-label="Chapter 3">03</span>
          <div><h2 id="attention-title">Who gets attention?</h2><p>“The battery and beacon are inside. Check it.” Change what the query is looking for.</p></div>
        </header>
        <div className="panel split">
          <div className="station">
            <h3>Query for “it”</h3>
            <div className="choices" role="group" aria-label="Query vector">
              <button type="button" data-query="power" aria-pressed={queryMode === "power"} onClick={() => setQueryMode("power")}>Power</button>
              <button type="button" data-query="navigation" aria-pressed={queryMode === "navigation"} onClick={() => setQueryMode("navigation")}>Navigation</button>
            </div>
            <p className="signal-vector"><span>Query vector</span><code id="query-vector">{vector(query)}</code></p>
            <p className="signal-vector"><span>Mixed value vector</span><code id="mixed-vector" aria-live="polite">{vector(mix)}</code></p>
          </div>
          <div className="station readout">
            <h3>Attention weights</h3>
            <ProbabilityBars id="attention-weights" label="Attention weights over two earlier tokens" entries={attentionTokens.map(({ label }, index) => ({ label, probability: weights[index] }))} />
            <p className="fine">These weights control how much of each token’s value vector flows into the result.</p>
          </div>
        </div>
        <details className="notes">
          <summary>Under the hood <span>Query · key · value</span></summary>
          <div className="notes-body">
            <p><strong>Compare.</strong> The query says what information to look for. Each earlier token’s key is matched against it using a dot product. Divide each score by <code>√2</code> here because the keys have two dimensions.</p>
            <p><strong>Mix.</strong> Softmax turns those scores into weights that add to 1. Multiply each value vector by its attention weight and add them together.</p>
            <pre id="attention-math" aria-label="Current scaled dot-product attention calculation">{attentionMath}</pre>
            <p>The lab supplies the vectors by hand and shows two candidate positions. In a Transformer, learned matrices produce queries, keys, and values from token representations. A causal mask blocks future positions. Multiple attention heads can mix different information, and feed-forward layers further transform each position before the next block. <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a></p>
          </div>
        </details>
      </section>

      <section id="silicon" className="chapter" aria-labelledby="silicon-title">
        <header className="chapter-head">
          <span className="chapter-number" aria-label="Chapter 4">04</span>
          <div><h2 id="silicon-title">Follow the signal</h2><p>Trace a GPU-backed run from the app down to gates, using the current numbers from your training lab.</p></div>
        </header>
        <div className="panel hardware">
          <figure className="workbench">
            <img src={import.meta.env.BASE_URL + "assets/workbench.webp"} width={1080} height={720} loading="lazy" alt="The pilot and robot inspect a microchip on the hatch’s circuit board." />
            <figcaption>“It all comes down to moving numbers and doing math.”</figcaption>
          </figure>
          <div className="station">
            <div className="choices hardware-steps" role="group" aria-label="Stages of a model run">
              <button type="button" data-stage="0" aria-pressed={hardwareStage === 0} onClick={() => setHardwareStage(0)}>App</button>
              <button type="button" data-stage="1" aria-pressed={hardwareStage === 1} onClick={() => setHardwareStage(1)}>Runtime</button>
              <button type="button" data-stage="2" aria-pressed={hardwareStage === 2} onClick={() => setHardwareStage(2)}>Memory</button>
              <button type="button" data-stage="3" aria-pressed={hardwareStage === 3} onClick={() => setHardwareStage(3)}>Compute</button>
              <button type="button" data-stage="4" aria-pressed={hardwareStage === 4} onClick={() => setHardwareStage(4)}>Gates</button>
              <button type="button" data-stage="5" aria-pressed={hardwareStage === 5} onClick={() => setHardwareStage(5)}>Return</button>
            </div>
            <div className="hardware-detail" aria-live="polite">
              <h3 id="hardware-title">{stage.title}</h3>
              <p id="hardware-body">{stage.body}</p>
              <pre id="hardware-data">{stage.data}</pre>
            </div>
          </div>
        </div>
        <details className="notes">
          <summary>Under the hood <span>Local and hosted inference</span></summary>
          <div className="notes-body">
            <p><strong>Local.</strong> The CPU runs the app and the model runtime. For a GPU-backed calculation, the runtime passes instructions and buffer references through an API such as Metal. The GPU runs the kernel and writes the result to a buffer. <a href="https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu">Apple’s Metal compute walkthrough</a></p>
            <p><strong>Hosted.</strong> The browser sends text to a server, often as JSON over HTTPS. The server tokenizes the text, runs inference on its own hardware, and can stream decoded text back in chunks. Your browser renders those chunks as they arrive.</p>
            <p><strong>Performance.</strong> Memory capacity determines what fits. Bandwidth determines how quickly weights and intermediate values can move. Lower-precision representations can shrink those transfers. A Transformer’s key-value cache saves previously computed keys and values during generation at the cost of more memory.</p>
          </div>
        </details>
      </section>
      <footer className="site-footer"><a href="#top">Back to the cargo bay ↑</a></footer>
    </main>
  </>;
}

mount(<Home />);
