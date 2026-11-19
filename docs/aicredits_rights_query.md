# AICredits output-rights position

## What was checked (2026-11-18)

| Question | AICredits Terms of Service | AICredits Privacy Policy |
|---|---|---|
| Who owns outputs? | **Not addressed** | — |
| May outputs be used to train other models? | **Not addressed** — neither granted nor prohibited | — |
| Do upstream provider terms flow through? | **Not addressed** (§8 only acknowledges third-party providers) | — |
| Prohibited uses | §5: illegal use, **IP infringement**, harmful content, rate-limit bypass, resale, crypto mining | — |
| Are prompts/responses retained? | — | §10: logged with content, **deleted after 7 days** |
| Are prompts/responses used for training? | — | §2: **"We do not use your prompts or responses to train AI models"** |

Sources: <https://aicredits.in/terms>, <https://aicredits.in/privacy>.

## Position taken

1. The gateway grants no explicit right to train on outputs, and none is
   prohibited. The upstream model's own terms are therefore the operative
   question, via the gateway's §5 IP clause.
2. DeepSeek's Open Platform Terms §4.2(3) explicitly permit "training other
   models (such as model distillation)". Generation is therefore restricted to
   `deepseek/*` models in code (`ALLOWLISTED_GENERATION_PROVIDERS` in
   `app/core/config.py`).
3. The gateway also routes `anthropic/*` and `openai/*` models. Both providers'
   terms prohibit using outputs to train competing models, so they are refused
   by the generator regardless of quality.
4. The gap is disclosed, not resolved: we are AICredits' customer, not
   DeepSeek's. A written confirmation is requested below; if it arrives it is
   attached to the report as an appendix.

## Email to send (fill the placeholders; send from your own account)

> **To:** AICredits support (address from your dashboard)
> **Subject:** Use of API outputs to train a model — academic project
>
> Hello,
>
> I am a B.Tech CSE student using AICredits for a final-year academic project.
> I am generating around 150 synthetic (fictional) resumes and job descriptions
> through `<MODEL ID>` and would like to use those outputs to fine-tune a small
> open-source model (Qwen2.5, Apache-2.0) for skill extraction. No real
> personal data is sent through the API.
>
> Your Terms of Service do not address ownership or permitted uses of outputs.
> Could you please confirm in writing that customers may use outputs obtained
> through AICredits to train other models, subject to the upstream provider's
> terms (DeepSeek's terms permit this, §4.2(3))?
>
> Account: `<YOUR ACCOUNT ID — not your API key>`
>
> Thank you,
> `<YOUR NAME>`

**Never include the API key in this email.**
