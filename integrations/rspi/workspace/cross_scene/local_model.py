"""Separate CPU/Metal worker. No model registry or external chat service."""
from pathlib import Path
import json,sys,contextlib
with contextlib.redirect_stdout(sys.stderr):
    from mlx_lm import load,generate
    from mlx_lm.sample_utils import make_sampler
    model,tok=load(str(Path(__file__).resolve().parent/"planner/weights"),tokenizer_config={"trust_remote_code":False})
    sampler=make_sampler(temp=0.)
for line in sys.stdin:
    with contextlib.redirect_stdout(sys.stderr):
        messages=json.loads(line)
        prompt=tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        output=generate(model,tok,prompt=prompt,max_tokens=180,sampler=sampler,verbose=False)
    print(json.dumps(dict(text=output),ensure_ascii=False),flush=True)
