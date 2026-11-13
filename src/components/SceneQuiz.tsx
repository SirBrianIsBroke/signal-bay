import { useState, type ReactNode } from 'react';

export type Answer = { label: ReactNode; feedback: string; correct?: boolean };

export function SceneQuiz({ id, question, hint, answers, solved = false, onSolved }: {
  id: string;
  question: ReactNode;
  hint?: ReactNode;
  answers: Answer[];
  solved?: boolean;
  onSolved?: () => void;
}) {
  const [choice, setChoice] = useState<number | null>(null);
  const selected = choice ?? (solved ? answers.findIndex((answer) => answer.correct) : -1);
  const answer = answers[selected];

  return <section className="scene-quiz" aria-labelledby={id + '-question'}>
    <h2 id={id + '-question'}>{question}</h2>
    <div className="scene-choices" role="group" aria-labelledby={id + '-question'}>
      {answers.map((option, index) => <button key={index} type="button" data-answer={index}
        data-correct={option.correct ? '' : undefined} aria-pressed={selected === index}
        onClick={() => { setChoice(index); if (option.correct) onSolved?.(); }}>
        {option.label}
      </button>)}
    </div>
    {hint && <details className="scene-hint"><summary>Hint</summary><p>{hint}</p></details>}
    <p className="scene-feedback" id={id + '-feedback'} role="status" hidden={!answer}
      data-result={answer ? (answer.correct ? 'correct' : 'retry') : undefined}>{answer?.feedback}</p>
  </section>;
}
