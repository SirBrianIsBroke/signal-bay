import { useState } from 'react';
import { SceneQuiz } from '../components/SceneQuiz';
import { mount } from '../mount';
import { SiteHeader } from '../components/SiteHeader';
import '../guided.css';

const tokens = ['<start>', 'robot', 'noon', 'repair', 'fore', 'requests', 'battery', '<end>'];

function Transformer() {
  const [position, setPosition] = useState(5);

  return <>
    <SiteHeader skipLabel="Skip to the lesson" navLabel="Course navigation"><a href="./#course">Course map</a><a href="lab.html">Previous lab</a></SiteHeader>

    <main className="wrap guided" id="main">
      <article className="guided-scene">
        <header>
          <h1>Build a Transformer</h1>
          <p className="scene-lead">The last model could read two words. The ship’s next log entry needs more context. Build a decoder that can look back across the line to decide what goes in the cargo bay.</p>
        </header>
        <div className="panel scene-grid">
          <div className="station">
            <h2>Read the clues</h2>
            <pre>{"<start> robot noon repair fore requests …"}</pre>
            <p><code>repair</code> tells you the job. <code>fore</code> tells you where. Together they tell you which part to fetch. A model that only sees <code>requests</code> gets neither clue.</p>
            <p>If you finished <a href="lab.html">Train the Cargo Log</a>, you already know how embeddings, scores, and cross-entropy work. Here we’ll add a way for positions to share information.</p>
          </div>
          <figure className="scene-art">
            <img src={import.meta.env.BASE_URL + "assets/workbench.webp"} width={1080} height={720} alt="The pilot and robot inspect the ship’s control board." />
            <figcaption>“Read the whole line before you pick a part.”</figcaption>
          </figure>
        </div>

        <section className="chapter" id="mask">
          <header className="chapter-head">
            <span className="chapter-number" aria-hidden="true">01</span>
            <div><h2>Who can see what?</h2><p>At each position, the model learns to predict the token immediately after it. Choose the last token it can read and see which positions are available to attention.</p></div>
          </header>
          <div className="panel scene-grid">
            <div className="station">
              <h3>Choose an input position</h3>
              <div className="choices" id="mask-positions" role="group" aria-label="Input position">
                {tokens.slice(0, -1).map((token, index) => <button key={token} type="button" data-position={index}
                  aria-pressed={position === index} onClick={() => setPosition(index)}>{token}</button>)}
              </div>
              <p>Predicting <code>battery</code> from <code>requests</code> works as a training example only if the model cannot read <code>battery</code> yet.</p>
            </div>
            <div className="station readout" aria-live="polite">
              <h3 id="mask-heading">Predict from “{tokens[position]}”</h3>
              <dl className="example-data">
                <div><dt>Can read</dt><dd id="mask-visible">{tokens.slice(0, position + 1).join(' ')}</dd></div>
                <div><dt>Hidden by the mask</dt><dd id="mask-hidden">{tokens.slice(position + 1, -1).join(' ') || 'None in the input'}</dd></div>
                <div><dt>Training target</dt><dd id="mask-target">{tokens[position + 1]}</dd></div>
              </dl>
            </div>
          </div>
          <details className="scene-math">
            <summary>Why shift the labels?</summary>
            <p>The training loop gets an entire log, so it can compute a loss at every input position in one pass. For a sequence of eight tokens, <code>tokens[:-1]</code> gives seven input positions, while <code>tokens[1:]</code> supplies the seven next-token labels. The causal mask blocks columns to the right of each input position. This makes training respect the same information limit as generation.</p>
          </details>
          <SceneQuiz id="mask" question="When “repair” is the last token you’ve read, can attention use “fore” to predict it?"
            answers={[
              { label: "Yes, the whole line is in the training batch", feedback: "The training code knows fore as the target, but it hides fore from this position’s attention. Otherwise the prediction could copy its own answer." },
              { label: "No, “fore” is the next token", feedback: "Right. Fore comes after repair. The mask lets this position read repair and anything before it.", correct: true },
            ]} />
        </section>

        <section className="chapter" id="block">
          <header className="chapter-head">
            <span className="chapter-number" aria-hidden="true">02</span>
            <div><h2>Trace one decoder block</h2><p>Follow one batch of token IDs until it becomes next-token scores.</p></div>
          </header>
          <ol className="tensor-flow" aria-label="Shapes through the Transformer">
            <li><strong>Token IDs</strong><code>[B, T]</code><small>One number per position</small></li>
            <li><strong>Embeddings</strong><code>[B, T, 24]</code><small>Learned word and position vectors</small></li>
            <li><strong>Decoder block</strong><code>[B, T, 24]</code><small>Masked attention and a feed-forward layer</small></li>
            <li><strong>Output scores</strong><code>[B, T, 19]</code><small>One score per vocabulary word</small></li>
          </ol>
          <div className="notes-body">
            <p><strong>Attention mixes positions.</strong> A query represents what a position is looking for. Keys represent what each position can match. Their dot products give match scores. Mask future positions, apply softmax across the allowed scores, then use those probabilities to mix the value vectors.</p>
            <pre>{"scores = (Q @ transpose(K)) / sqrt(head_width)\nweights = softmax(mask_future_positions(scores))\nmixed = weights @ V"}</pre>
            <p><strong>The rest of the block transforms each position.</strong> Three attention heads each work with eight features. A projection combines them. The block adds that result back to its input, then applies a feed-forward network independently at each position. These additions are <strong>residual connections</strong>. Layer normalization rescales the features before each sublayer in this model.</p>
            <p><a href="./#attention">Try the query, key, and value demo</a> · <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a> · <a href="https://www.tensorflow.org/api_docs/python/tf/keras/layers/MultiHeadAttention">TensorFlow attention API</a></p>
          </div>
        </section>

        <section className="chapter" id="train">
          <header className="chapter-head">
            <span className="chapter-number" aria-hidden="true">03</span>
            <div><h2>Train and reload it</h2><p>The script generates its own cargo logs and runs on CPU. Use the same Python environment as the previous lab, or set up a new one there.</p></div>
          </header>
          <div className="panel scene-grid">
            <div className="station">
              <h3>Run the training loop</h3>
              <a className="button primary" href={import.meta.env.BASE_URL + "labs/mini_transformer.py"} download>Download mini_transformer.py ↓</a>
              <pre>{"python mini_transformer.py --steps 0\npython mini_transformer.py --save cargo.weights.h5"}</pre>
              <p className="fine">The first command shows random weights. The second trains for 220 steps. At each step, TensorFlow computes the gradient of next-token cross-entropy and Adam uses it to update the weights.</p>
            </div>
            <div className="station readout">
              <h3>Use your saved model</h3>
              <pre>{"python mini_transformer.py \\\n  --load cargo.weights.h5 \\\n  --prompt \"<start> robot noon navigate aft requests\""}</pre>
              <p className="fine">It chooses the highest-scoring token, appends it, then repeats until the end token or the context limit. Change <code>aft</code> to <code>fore</code>. Which cargo should change?</p>
            </div>
          </div>
        </section>

        <section className="chapter" id="evaluate">
          <header className="chapter-head">
            <span className="chapter-number" aria-hidden="true">04</span>
            <div><h2>Find out what it learned</h2><p>Compare the Transformer with a model that only looks at the previous word. Evaluate on operator and shift pairs held out of training.</p></div>
          </header>
          <div className="notes-body">
            <p>With the default seed, the Transformer predicted the cargo correctly for <strong>16 of 16</strong> held-out logs. The previous-word baseline got <strong>4 of 16</strong>. Cargo loss improved from 1.640 for the baseline to about 0.010 for the Transformer. The tiny corpus follows a fixed rule. This measures transfer to new operator and shift pairs under that rule.</p>
            <p>The script also changes the last input token and checks that earlier logits stay fixed. This is a test of the mask. Try it yourself: compare results with <code>--steps 20</code> and <code>--steps 220</code>. Record your hypothesis, the two cargo losses, and one limit of the experiment.</p>
          </div>
        </section>

        <section className="chapter" id="serve">
          <header className="chapter-head">
            <span className="chapter-number" aria-hidden="true">05</span>
            <div><h2>Serve your model</h2><p>Load the saved weights into a local Python server. Send it a prompt as JSON and read its continuation.</p></div>
          </header>
          <div className="panel scene-grid">
            <div className="station">
              <h3>Start the server</h3>
              <a className="button" href={import.meta.env.BASE_URL + "labs/serve_transformer.py"} download>Download serve_transformer.py ↓</a>
              <pre>{"python serve_transformer.py cargo.weights.h5"}</pre>
              <p className="fine">Keep the server script, training script, and weights in the same folder. The server listens only on your machine.</p>
            </div>
            <div className="station readout">
              <h3>Send a request in a second terminal</h3>
              <pre>{"curl http://127.0.0.1:8765/generate \\\n  -H 'Content-Type: application/json' \\\n  -d '{\"prompt\":\"<start> robot noon repair fore requests\"}'"}</pre>
              <p className="fine">Send the same request twice. Compare <code>generation_ms</code>, which measures token generation inside the server. It excludes network time and model loading.</p>
            </div>
          </div>
          <p className="scene-bridge"><a href="./#silicon">Follow the matrix multiplications into memory and the GPU →</a></p>
        </section>
      </article>
      <footer className="site-footer"><a href="./#course">Back to the course map ↑</a></footer>
    </main>
  </>;
}

mount(<Transformer />);
