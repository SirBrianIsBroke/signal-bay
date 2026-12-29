import { useEffect, useRef, useState, type MouseEvent } from 'react';
import { SceneQuiz } from '../components/SceneQuiz';
import { fixed, sigmoid } from '../math';
import { mount } from '../mount';
import { SiteHeader } from '../components/SiteHeader';
import '../guided.css';

const scenes = [
  ['task', 'The prediction problem'],
  ['weights', 'Compute a score'],
  ['probability', 'Turn a score into a probability'],
  ['loss', 'Measure the mistake'],
  ['learn', 'Change a weight'],
  ['python', 'Train a neuron in Python'],
  ['layers', 'Connect neurons into layers'],
  ['language', 'Predict the next word'],
] as const;

type SceneId = (typeof scenes)[number][0];
const storageKey = 'signal-bay-foundations-v1';
const isScene = (value: unknown): value is SceneId => scenes.some(([id]) => id === value);
const sceneFromHash = () => {
  const id = location.hash.slice(1);
  return isScene(id) ? id : undefined;
};

function readProgress(): { current: SceneId; solved: SceneId[] } {
  try {
    const raw = localStorage.getItem(storageKey);
    const saved: { current?: unknown; solved?: unknown } | null =
      raw && raw.length <= 4096 ? JSON.parse(raw) : null;
    return {
      current: isScene(saved?.current) ? saved.current : 'task',
      solved: Array.isArray(saved?.solved) ? [...new Set(saved.solved.filter(isScene))] : [],
    };
  } catch {
    return { current: 'task', solved: [] };
  }
}

const firstUpdate = 'First step: the slope is −0.500 and the learning rate is 0.4.';
const signed = (value: string | number) => String(value).replace(/^-/, '−');
const pct = (value: number) => (value * 100).toFixed(1) + '%';

function Foundations() {
  const [saved] = useState(readProgress);
  const [scene, setScene] = useState(() => sceneFromHash() ?? saved.current);
  const [solved, setSolved] = useState(saved.solved);
  const menu = useRef<HTMLDetailsElement>(null);
  const main = useRef<HTMLElement>(null);
  const shouldFocus = useRef(false);
  const index = scenes.findIndex(([id]) => id === scene);
  const previous = scenes[index - 1]?.[0];
  const next = scenes[index + 1]?.[0];

  useEffect(() => {
    if (!location.hash) history.replaceState(null, '', '#' + scene);
    try {
      localStorage.setItem(storageKey, JSON.stringify({ current: scene, solved }));
    } catch {
      // The lesson remains usable when storage is unavailable.
    }
    if (shouldFocus.current) {
      shouldFocus.current = false;
      main.current?.querySelector<HTMLElement>('article:not([hidden]) h1')?.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: 'instant' });
    }
  }, [scene, solved]);

  useEffect(() => {
    function syncScene() {
      const id = sceneFromHash();
      if (id) {
        shouldFocus.current = true;
        setScene(id);
        if (menu.current) menu.current.open = false;
      }
    }
    window.addEventListener('hashchange', syncScene);
    return () => window.removeEventListener('hashchange', syncScene);
  }, []);

  function navigate(event: MouseEvent<HTMLAnchorElement>, id: SceneId) {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (menu.current) menu.current.open = false;
    if (id === scene) {
      main.current?.querySelector<HTMLElement>('article:not([hidden]) h1')?.focus({ preventScroll: true });
      return;
    }
    history.pushState(null, '', '#' + id);
    shouldFocus.current = true;
    setScene(id);
  }

  function remember(id: SceneId) {
    setSolved((current) => current.includes(id) ? current : [...current, id]);
  }

  const [power, setPower] = useState(true);
  const [latch, setLatch] = useState(false);
  const [score, setScore] = useState(-1);
  const [opened, setOpened] = useState(true);
  const [weight, setWeight] = useState(0);
  const [update, setUpdate] = useState(firstUpdate);
  const probability = sigmoid(score);
  const observed = opened ? 0.8 : 0.2;
  const predicted = sigmoid(weight);

  function takeStep() {
    const gradient = predicted - 1;
    const nextWeight = weight - 0.4 * gradient;
    setWeight(nextWeight);
    setUpdate(fixed(weight) + ' − 0.4 × (' + signed(fixed(gradient)) + ') ≈ ' + fixed(nextWeight));
  }
  return <>
    <SiteHeader skipLabel="Skip to the lesson" navLabel="Course navigation"><a href="./#course">Course map</a></SiteHeader>

    <main className="wrap guided" id="main" ref={main}>
      <div className="guided-top">
        <div className="guided-position">
          <span className="guided-unit">Foundations</span>
          <span id="scene-count">Scene {index + 1} of {scenes.length}</span>
        </div>
        <details id="scene-menu" ref={menu}>
          <summary>Scene list</summary>
          <ol>
            {scenes.map(([id, title]) => <li key={id}>
              <a href={'#' + id} aria-current={scene === id ? 'step' : undefined} onClick={(event) => navigate(event, id)}>{title}</a>
            </li>)}
          </ol>
        </details>
      </div>
      <progress id="scene-progress" max={scenes.length} value={index + 1} aria-label="Position in Foundations"></progress>

      <article className="guided-scene" id="task" data-scene hidden={scene !== "task"}>
        <h1 tabIndex={-1}>The prediction problem</h1>
        <p className="scene-lead">The hatch has two sensors. The pilot wants a program that reads them and predicts whether the hatch will open.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>One example from the log</h2>
            <dl className="example-data">
              <div><dt>Power on?</dt><dd>Yes <code>1</code></dd></div>
              <div><dt>Latch released?</dt><dd>No <code>0</code></dd></div>
              <div><dt>Did it open?</dt><dd>No <code>0</code></dd></div>
            </dl>
            <p>The first two numbers are the <strong>inputs</strong>. The last number is the <strong>label</strong>, the outcome we observed. In Python we could store the pair as <code>([1, 0], 0)</code>.</p>
          </div>
          <figure className="scene-art">
            <img src={import.meta.env.BASE_URL + "assets/cargo-hatch.webp"} width={1344} height={756} alt="The pilot and robot peer at a cargo hatch." fetchPriority="high" />
            <figcaption>“Power’s on. The latch is still locked.”</figcaption>
          </figure>
        </div>
        <p className="scene-bridge">Think of a <strong>model</strong> as a function from inputs to a prediction. Training adjusts numbers inside that function using examples with known answers.</p>
        <SceneQuiz id="task" solved={solved.includes("task")} onSolved={() => remember("task")}
          question={<>Which values should we pass to the model when we want a prediction?</>}
          hint={<>What can you read before you find out whether the hatch opens?</>}
          answers={[
            { label: <>Both sensor readings and the outcome</>, feedback: "The outcome is what we want the model to predict. At prediction time, it gets the two sensor readings." },
            { label: <>The two sensor readings</>, feedback: "Exactly. The model takes the sensor readings and predicts whether the hatch will open. During training we use the observed outcome to judge its guess.", correct: true },
            { label: <>Only the outcome</>, feedback: "The observed outcome is the answer. The model needs the sensor readings to make its own guess." },
          ]} />
      </article>

      <article className="guided-scene" id="weights" data-scene hidden={scene !== "weights"}>
        <h1 tabIndex={-1}>Compute a score</h1>
        <p className="scene-lead">Our first model is one neuron. Give each input a multiplier, add the products, then add a constant.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Two inputs, one number out</h2>
            <p>A <strong>weight</strong> multiplies one input. The <strong>bias</strong> shifts the score even when both inputs are zero. We’ll use weights of <code>2</code> and <code>2</code>, and a bias of <code>−3</code>.</p>
            <pre>{"score = 2 * power + 2 * latch - 3"}</pre>
          </div>
          <div className="station readout">
            <h2>Try the sensors</h2>
            <div className="checks">
              <label className="check"><input id="guide-power" type="checkbox" checked={power} onChange={(event) => setPower(event.target.checked)} /> Power on</label>
              <label className="check"><input id="guide-latch" type="checkbox" checked={latch} onChange={(event) => setLatch(event.target.checked)} /> Latch released</label>
            </div>
            <output className="scene-equation" id="guide-sum">2 × {Number(power)} + 2 × {Number(latch)} − 3 = {signed(2 * Number(power) + 2 * Number(latch) - 3)}</output>
            <p className="fine">Unchecked means <code>0</code>. Checked means <code>1</code>.</p>
          </div>
        </div>
        <p className="scene-bridge">This calculation is a <strong>weighted sum plus a bias</strong>. A list of inputs like <code>[1, 0]</code> is a vector. Multiply matching entries of the input and weight vectors and add them to get a <strong>dot product</strong>.</p>
        <SceneQuiz id="weights" solved={solved.includes("weights")} onSolved={() => remember("weights")}
          question={<>If both sensors read 0, what score do you get?</>}
          hint={<>Turn both switches off and trace the expression from left to right.</>}
          answers={[
            { label: <>0</>, feedback: "Both products are zero. The bias still gets added, so the score is −3." },
            { label: <>2</>, feedback: "The weights are multiplied by the inputs, so they contribute zero here. Check the constant at the end of the expression." },
            { label: <>−3</>, feedback: "Exactly. The two products vanish and the bias remains: 2 × 0 + 2 × 0 − 3 = −3.", correct: true },
          ]} />
      </article>

      <article className="guided-scene" id="probability" data-scene hidden={scene !== "probability"}>
        <h1 tabIndex={-1}>Turn a score into a probability</h1>
        <p className="scene-lead">A score can be any number. To express confidence that the hatch will open, we need a number between 0 and 1.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>A function that bends the score</h2>
            <p><strong>Sigmoid</strong> converts the raw score into an estimate of <code>P(open)</code>. A score of zero gives 50%. Higher scores move toward 100%, and lower scores move toward 0%.</p>
            <pre>{"from math import exp\n\np_open = 1 / (1 + exp(-score))"}</pre>
          </div>
          <div className="station readout">
            <h2>Try three scores</h2>
            <div className="choices guide-scores" role="group" aria-label="Raw score">
              <button type="button" data-score="-1" aria-pressed={score === -1} onClick={() => setScore(-1)}>−1</button>
              <button type="button" data-score="0" aria-pressed={score === 0} onClick={() => setScore(0)}>0</button>
              <button type="button" data-score="1" aria-pressed={score === 1} onClick={() => setScore(1)}>+1</button>
            </div>
            <output className="scene-equation" id="guide-probability">{pct(probability)} chance of opening</output>
            <div className="guide-meter" aria-hidden="true"><span id="guide-probability-bar" style={{ width: pct(probability) }}></span></div>
          </div>
        </div>
        <p className="scene-bridge">Sigmoid is an <strong>activation function</strong>. Our neuron now has two operations: calculate a score, then apply sigmoid. Try both sensors on in the previous scene to see where the <code>+1</code> score came from.</p>
        <SceneQuiz id="probability" solved={solved.includes("probability")} onSolved={() => remember("probability")}
          question={<>If the raw score is 0, what probability does the model output?</>}
          hint={<>What do you get when you put <code>0</code> into the formula and use <code>exp(0) = 1</code>?</>}
          answers={[
            { label: <>0%</>, feedback: "A score is the input to sigmoid. Sigmoid puts a score of zero at the midpoint of the probability range." },
            { label: <>50%</>, feedback: "Exactly. exp(0) is 1, so sigmoid(0) is 1 ÷ (1 + 1) = 0.5.", correct: true },
            { label: <>100%</>, feedback: "A very large positive score would get close to 100%. Zero gives equal probability to open and closed." },
          ]} />
      </article>

      <article className="guided-scene" id="loss" data-scene hidden={scene !== "loss"}>
        <h1 tabIndex={-1}>Measure the mistake</h1>
        <p className="scene-lead">The model says there’s an 80% chance of opening. The pilot checks the actual outcome. How much credit should that prediction get?</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Look up the probability of what happened</h2>
            <p>For one example, <strong>loss</strong> is a number that penalizes a prediction. We use the negative natural log of the probability assigned to the actual outcome. This is called <strong>cross-entropy</strong>.</p>
            <pre>{"from math import log\n\nloss = -log(probability_of_actual_outcome)"}</pre>
          </div>
          <div className="station readout">
            <h2>Change the observed outcome</h2>
            <div className="choices" role="group" aria-label="Actual hatch outcome">
              <button type="button" data-outcome="1" aria-pressed={opened} onClick={() => setOpened(true)}>Opened</button>
              <button type="button" data-outcome="0" aria-pressed={!opened} onClick={() => setOpened(false)}>Stayed closed</button>
            </div>
            <output className="scene-equation" id="guide-loss">−ln({fixed(observed, 2)}) ≈ {fixed(-Math.log(observed))} loss</output>
            <p className="fine">The prediction stays fixed at 80% open and 20% closed.</p>
          </div>
        </div>
        <p className="scene-bridge">Lower loss means the model gave more probability to what actually happened. A confident wrong guess gets a bigger penalty than an uncertain guess.</p>
        <SceneQuiz id="loss" solved={solved.includes("loss")} onSolved={() => remember("loss")}
          question={<>If the hatch stays closed, what probability goes inside the log?</>}
          hint={<>The two probabilities add to one. Which outcome actually happened?</>}
          answers={[
            { label: <>0.20</>, feedback: "Exactly. Closed is the actual outcome. The model gave it 1 − 0.80 = 0.20, so the loss is −ln(0.20) ≈ 1.609.", correct: true },
            { label: <>0.80</>, feedback: "0.80 is the probability of opening. Use the probability of the observed outcome, which is closed in this case." },
            { label: <>1.00</>, feedback: "1 is the total probability of both outcomes. The loss uses only the share assigned to what happened." },
          ]} />
      </article>

      <article className="guided-scene" id="learn" data-scene hidden={scene !== "learn"}>
        <h1 tabIndex={-1}>Change a weight</h1>
        <p className="scene-lead">Start a fresh neuron with a weight of zero. The hatch actually opened, but the neuron gives it only a 50% chance. Can we make the prediction better?</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Follow the slope downhill</h2>
            <p>The <strong>gradient</strong> tells us how the loss changes as a parameter increases a little. A negative gradient means a small increase in the weight lowers the loss. <strong>Gradient descent</strong> subtracts the gradient times a step size, called the <strong>learning rate</strong>.</p>
            <pre>{"weight = weight - learning_rate * gradient"}</pre>
            <p className="fine">Here we train just one weight. Its input is 1. The other weight and bias are fixed at zero.</p>
          </div>
          <div className="station readout">
            <h2>Train on one example</h2>
            <dl className="metrics">
              <div><dt>Weight</dt><dd id="guide-weight">{fixed(weight)}</dd></div>
              <div><dt>P(open)</dt><dd id="guide-open">{pct(predicted)}</dd></div>
              <div><dt>Loss</dt><dd id="guide-train-loss">{fixed(-Math.log(predicted))}</dd></div>
            </dl>
            <div className="choices">
              <button type="button" className="primary" id="guide-train" onClick={takeStep}>Take one step</button>
              <button type="button" id="guide-reset" onClick={() => { setWeight(0); setUpdate(firstUpdate); }}>Reset</button>
            </div>
            <p id="guide-update" className="fine" role="status">{update}</p>
          </div>
        </div>
        <details className="scene-math">
          <summary>Work through the first update</summary>
          <p>Here <code>score = weight × 1</code>. With sigmoid and cross-entropy, the loss slope with respect to the score is <code>p − y</code>, where <code>y = 1</code> for an open hatch. The score changes one-for-one with this weight because the input is 1, so the weight slope is also <code>0.5 − 1 = −0.5</code>.</p>
          <pre>{"new weight = 0 − 0.4 × (−0.5) = 0.2\nnew P(open) = sigmoid(0.2) ≈ 55.0%"}</pre>
        </details>
        <SceneQuiz id="learn" solved={solved.includes("learn")} onSolved={() => remember("learn")}
          question={<>With a negative slope, which way does gradient descent move the weight?</>}
          hint={<>What is <code>0 − 0.4 × (−0.5)</code>?</>}
          answers={[
            { label: <>Down</>, feedback: "The update subtracts a negative number. That adds to the current weight." },
            { label: <>Up</>, feedback: "Exactly. Subtracting a negative raises the weight. Here that raises P(open), which lowers loss on this example.", correct: true },
            { label: <>It stays the same</>, feedback: "With a positive learning rate and a nonzero gradient, the weight changes. Think about what subtracting a negative does." },
          ]} />
      </article>

      <article className="guided-scene" id="python" data-scene hidden={scene !== "python"}>
        <h1 tabIndex={-1}>Train a neuron in Python</h1>
        <p className="scene-lead">One training example teaches the neuron to favor one outcome. Use all four sensor combinations to learn when the hatch should open and when it should stay closed.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Read the training loop</h2>
            <pre>{"for step in range(steps):\n    # With the current weights:\n    # 1. Predict for each example.\n    # 2. Find its weight and bias gradients.\n    # 3. Average those gradients.\n    # 4. Update the weights and bias."}</pre>
            <p>One pass through this calculation is a <strong>training step</strong>. The examples whose gradients we average form a <strong>batch</strong>. Here each step uses all four examples.</p>
          </div>
          <div className="station readout">
            <h2>Run the first program</h2>
            <a className="button primary" href={import.meta.env.BASE_URL + "labs/one_neuron.py"} download>Download one_neuron.py <span aria-hidden="true">↓</span></a>
            <pre>{"python3 one_neuron.py --steps 0\npython3 one_neuron.py --steps 200"}</pre>
            <p className="fine">Run these commands from the folder with the download. The script uses Python’s standard library. Compare <code>P(open)</code> for <code>[1, 1]</code> before and after training.</p>
          </div>
        </div>
        <details className="scene-math">
          <summary>Read the result and its limits</summary>
          <p>Before training, all four examples get a 50% prediction. After 200 steps, the model gives <code>[1, 1]</code> about 85% and <code>[0, 0]</code> less than 1%. Those four rows were used for training, so this shows how well the model fits its examples. On a larger task, keep separate examples for measuring performance on data the training loop never saw.</p>
        </details>
        <SceneQuiz id="python" solved={solved.includes("python")} onSolved={() => remember("python")}
          question={<>On a larger task, how would you check whether the model works on new data?</>}
          hint={<>Think about how you’d test code against cases you didn’t use while writing it.</>}
          answers={[
            { label: <>Read the loss on the examples it trained on</>, feedback: "Training loss measures how the model fits examples it has already seen. Evaluate on separate examples to check what transfers." },
            { label: <>Keep some labeled examples out of training and evaluate on those</>, feedback: "Exactly. Examples kept out of weight updates are called held-out data. They give you a better estimate of how well the model handles similar new examples.", correct: true },
            { label: <>Check whether the model sounds confident</>, feedback: "A high probability measures the model’s confidence. Checking the prediction against the actual outcome tells you if that confidence was justified." },
          ]} />
      </article>

      <article className="guided-scene" id="layers" data-scene hidden={scene !== "layers"}>
        <h1 tabIndex={-1}>Connect neurons into layers</h1>
        <p className="scene-lead">A single neuron combines the sensor readings once. A neural network can combine them in stages by feeding one layer’s outputs into the next.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Functions that feed functions</h2>
            <pre>{"hidden = [neuron_a(inputs), neuron_b(inputs)]\np_open = output_neuron(hidden)"}</pre>
            <p>Each hidden neuron has its own weights, bias, and activation. The output neuron reads the two new numbers. This trip from inputs to prediction is the <strong>forward pass</strong>.</p>
          </div>
          <figure className="scene-art">
            <img src={import.meta.env.BASE_URL + "assets/workbench.webp"} width={1080} height={720} alt="The pilot and robot examine the hatch control board." loading="lazy" />
            <figcaption>“Wire the first outputs into the next inputs.”</figcaption>
          </figure>
        </div>
        <details className="scene-math">
          <summary>How the earlier weights learn</summary>
          <p>The loss depends on the output score, which depends on a hidden activation, which depends on a weight. The <strong>chain rule</strong> multiplies the slopes along that path. Suppose the three slopes at the current weight are 0.4, 0.3, and 0.2. Then the loss slope with respect to that weight is 0.024 along this path.</p>
          <pre>{"loss slope per weight = loss slope per score\n                      × score slope per hidden activation\n                      × hidden activation slope per weight\n                      = 0.4 × 0.3 × 0.2 = 0.024"}</pre>
          <p>Add the contributions when more than one path depends on the same weight.</p>
          <p><strong>Backpropagation</strong> applies this idea from the loss backward through the network to calculate the gradients. Gradient descent uses those gradients to move the weights.</p>
        </details>
        <SceneQuiz id="layers" solved={solved.includes("layers")} onSolved={() => remember("layers")}
          question={<>In the code above, what goes into <code>output_neuron</code>?</>}
          hint={<>Read the right-hand side of <code>hidden = …</code>. What are the two elements of the list?</>}
          answers={[
            { label: <>The original sensor readings</>, feedback: "The sensor readings go into the hidden neurons first. Look at what the next line passes to output_neuron." },
            { label: <>The actual outcome from the log</>, feedback: "The label is used to calculate loss after the prediction. It is outside the forward pass." },
            { label: <>The two hidden neurons’ outputs</>, feedback: "Exactly. The output neuron reads the two activations produced by the hidden neurons. One layer’s outputs become the next layer’s inputs.", correct: true },
          ]} />
      </article>

      <article className="guided-scene" id="language" data-scene hidden={scene !== "language"}>
        <h1 tabIndex={-1}>Predict the next word</h1>
        <p className="scene-lead">The pilot types “pilot found …” into the cargo log. We can reuse the same training loop for a new job: predicting which piece of text comes next.</p>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Swap in a new task</h2>
            <p><strong>Input.</strong> The prefix “pilot found” becomes a list of token IDs. A <strong>token</strong> is a piece of text.</p>
            <p><strong>Label.</strong> In this example the next word was <code>beacon</code>. The original text supplies that label.</p>
            <p><strong>Output.</strong> The model produces one score per candidate token. <strong>Softmax</strong> converts the whole list of scores into probabilities that add to one.</p>
          </div>
          <div className="station readout">
            <h2>Example prediction</h2>
            <dl className="example-data">
              <div><dt>battery</dt><dd>30%</dd></div>
              <div><dt>beacon</dt><dd>60%</dd></div>
              <div><dt>map</dt><dd>10%</dd></div>
            </dl>
            <p className="fine">If the actual word is <code>beacon</code>, loss is still <code>−ln(0.60)</code>. We only changed where the probability came from.</p>
          </div>
        </div>
        <p className="scene-bridge">Generation repeats the prediction step. Choose a token, append it to the prefix, and predict again. The Python lab builds a small next-token network. Transformer lessons build up to how LLMs use longer context.</p>
        <SceneQuiz id="language" solved={solved.includes("language")} onSolved={() => remember("language")}
          question={<>What happens to the selected token before the next prediction?</>}
          hint={<>Imagine writing the next word yourself after reading “pilot found beacon”. Which words would you use as context?</>}
          answers={[
            { label: <>It immediately changes the model’s weights</>, feedback: "During ordinary generation, the weights stay fixed. The new token changes the input sequence." },
            { label: <>It joins the end of the input sequence</>, feedback: "Exactly. If beacon was selected, the next prediction is conditioned on pilot found beacon. Repeating this creates a sequence.", correct: true },
            { label: <>It is displayed and discarded</>, feedback: "The chosen token is part of the new context. It can change the probabilities for the next token." },
          ]} />
        <aside className="panel next-labs" aria-labelledby="next-labs-title">
          <div className="station">
            <h2 id="next-labs-title">Put it together</h2>
            <p>Start with the two-layer hatch model. When you can explain what one training step changes, take the same idea into the Python language model.</p>
            <div className="choices"><a className="button primary" href="./#training">Train the two-layer model</a><a className="button" href="lab.html">Build a language model</a></div>
          </div>
        </aside>
      </article>

      <nav className="scene-navigation" aria-label="Move between scenes">
        <a className="button" id="prev-scene" href={previous ? "#" + previous : undefined} hidden={!previous} onClick={(event) => previous && navigate(event, previous)}>← Previous scene</a>
        <a className="button primary" id="next-scene" href={next ? "#" + next : undefined} hidden={!next} onClick={(event) => next && navigate(event, next)}>Next scene →</a>
      </nav>
    </main>
  </>;
}

mount(<Foundations />);
