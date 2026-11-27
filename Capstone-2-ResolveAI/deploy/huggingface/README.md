# Deploy ResolveAI for free on Hugging Face Spaces

Hugging Face's basic CPU Space is free. LLMs use the **Groq API** and embeddings use **fastembed** (CPU, inside the container); Groq model access, quotas and pricing depend on your account.

## 1. Get the two free accounts
- Hugging Face: https://huggingface.co/join
- Groq API key: https://console.groq.com → API Keys → *Create API key*

## 2. Create the Space
Hugging Face → **New Space** → SDK **Docker** → template **Blank** → hardware **CPU basic (free)** → visibility **Private** (recommended).

## 3. Add the secret
Space → **Settings → Variables and secrets → New secret**: `RESOLVE_GROQ_API_KEY` = your Groq key.

## 4. Push the code
```bash
git clone https://huggingface.co/spaces/<your-user>/<your-space> hf-space
python deploy/huggingface/prepare_space.py hf-space      # copies the app + Dockerfile + Space card
cd hf-space && git add . && git commit -m "Deploy ResolveAI" && git push
```
The first build takes ~5-8 minutes. Open the Space URL: the Gradio support desk starts on the Space's port (7860).

## Notes
- Free CPU Spaces sleep after 48 h without traffic and wake on the next visit (state resets: the demo data is re-seeded).
- The image defaults to `openai/gpt-oss-20b` and `openai/gpt-oss-120b`; verify current Groq availability, rate limits and pricing before publishing. See [Groq's model catalog](https://console.groq.com/docs/models).
- A multi-agent message uses ~2-6 calls. Keep the Space **private** if you put a real API key in it, or add a `RESOLVE_API_KEY` secret.
