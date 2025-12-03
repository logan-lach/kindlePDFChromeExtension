# Quick Start: Hugging Face API Setup

## 1. Get Your Free API Token

Visit: https://huggingface.co/settings/tokens

Click "New token" → Give it a name → Copy the token

## 2. Update Your .env File

Add these lines to `/Users/loganlach/repo/kindlePDF_Project/.env`:

```bash
# Nougat API Configuration
NOUGAT_API_PROVIDER=huggingface
HUGGINGFACE_API_TOKEN=hf_your_token_here
```

Replace `hf_your_token_here` with your actual token.

## 3. Test It

```bash
source venv/bin/activate
python pdf_to_text.py testPDFs/paper1.pdf
```

The first request may take 20-30 seconds as the model loads, then subsequent requests are faster.

## Troubleshooting

**If you get "Model is loading":**
- Wait 20 seconds and try again
- This only happens on the first request

**If you get rate limit errors:**
- Free tier has limits
- Upgrade to paid ($0.06/hour) or use Replicate instead

**To switch to Replicate (faster, paid):**
1. Get token: https://replicate.com/account/api-tokens
2. Update .env:
   ```bash
   NOUGAT_API_PROVIDER=replicate
   REPLICATE_API_TOKEN=your_token_here
   ```
3. Install: `pip install replicate`
