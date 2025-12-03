# Nougat API Hosting Options

Since Nougat requires GPU and is resource-intensive, here are the best options for hosting it as an API:

## 🏆 Recommended Options

### 1. **Hugging Face Inference API** (Best for Testing)
- **Cost**: FREE tier available (rate-limited), then $0.06/hour
- **Setup Time**: 2 minutes
- **Pros**:
  - Zero infrastructure management
  - Free tier for testing
  - Automatic model loading
  - Simple REST API
- **Cons**:
  - Cold starts (20-30 seconds first request)
  - Rate limits on free tier
- **How to use**:
  ```python
  # Already implemented in nougat_api_client.py!
  # Just set in .env:
  NOUGAT_API_PROVIDER=huggingface
  HUGGINGFACE_API_TOKEN=your_token_here
  ```
- **Get token**: https://huggingface.co/settings/tokens

---

### 2. **Replicate** (Best for Production)
- **Cost**: Pay-per-use (~$0.0023 per second of processing)
- **Setup Time**: 5 minutes
- **Pros**:
  - No cold starts
  - Fast GPU inference
  - Reliable and scalable
  - Simple pricing
- **Cons**:
  - Costs money (but very affordable)
  - ~$0.05-0.15 per PDF typically
- **How to use**:
  ```python
  # Already implemented in nougat_api_client.py!
  # Just set in .env:
  NOUGAT_API_PROVIDER=replicate
  REPLICATE_API_TOKEN=your_token_here
  ```
- **Get token**: https://replicate.com/account/api-tokens
- **Pricing**: https://replicate.com/meta/nougat

---

### 3. **Modal** (Best for Custom Deployment)
- **Cost**: $0.00030/second GPU time (~$0.02-0.05 per PDF)
- **Setup Time**: 30 minutes
- **Pros**:
  - Full control over deployment
  - Very cost-effective
  - Scales to zero (no idle costs)
  - Fast cold starts (<10s)
- **Cons**:
  - Requires writing deployment code
  - Need to manage updates
- **How to deploy**:
  ```python
  # modal_nougat.py
  import modal
  
  stub = modal.Stub("nougat-api")
  image = modal.Image.debian_slim().pip_install("nougat-ocr")
  
  @stub.function(gpu="T4", image=image)
  def process_pdf(pdf_bytes):
      from nougat import NougatModel
      model = NougatModel.from_pretrained("facebook/nougat-base")
      return model.predict(pdf_bytes)
  
  @stub.webhook(method="POST")
  def api(pdf: bytes):
      return process_pdf.call(pdf)
  ```
- **Deploy**: `modal deploy modal_nougat.py`

---

### 4. **RunPod Serverless** (Best for High Volume)
- **Cost**: $0.00020/second GPU time
- **Setup Time**: 45 minutes
- **Pros**:
  - Cheapest GPU option
  - Good for high volume
  - Multiple GPU types available
- **Cons**:
  - More complex setup
  - Need Docker knowledge
- **Setup**: https://docs.runpod.io/serverless/overview

---

### 5. **Google Cloud Run + GPU** (Enterprise Option)
- **Cost**: ~$0.05-0.10 per PDF
- **Setup Time**: 1-2 hours
- **Pros**:
  - Enterprise-grade reliability
  - Integrates with GCP ecosystem
  - Auto-scaling
- **Cons**:
  - More expensive
  - Complex setup
  - Requires GCP account

---

## 💡 My Recommendation

**For your use case, I recommend:**

1. **Start with Hugging Face** (free testing)
   - Test the pipeline end-to-end
   - See if quality meets your needs
   - No cost to experiment

2. **Move to Replicate** (production)
   - Once you're happy with results
   - Simple, reliable, affordable
   - ~$0.05-0.15 per paper is very reasonable

3. **Consider Modal** (if processing many PDFs)
   - If you're processing >100 PDFs/month
   - Modal will be cheaper than Replicate
   - But requires more setup

---

## 📊 Cost Comparison (per 20-page PDF)

| Service | Cost per PDF | Cold Start | Speed |
|---------|-------------|------------|-------|
| Hugging Face (free) | $0.00 | 20-30s | Slow |
| Hugging Face (paid) | ~$0.03 | 20-30s | Slow |
| Replicate | ~$0.10 | 0s | Fast |
| Modal | ~$0.03 | 5-10s | Fast |
| RunPod | ~$0.02 | 10-15s | Fast |

---

## 🚀 Quick Start (Hugging Face)

1. Get free API token: https://huggingface.co/settings/tokens

2. Add to `.env`:
   ```bash
   NOUGAT_API_PROVIDER=huggingface
   HUGGINGFACE_API_TOKEN=hf_your_token_here
   ```

3. Install lightweight dependencies:
   ```bash
   pip install PyMuPDF reportlab Pillow anthropic python-dotenv requests
   ```

4. Run:
   ```bash
   python pdf_to_text.py paper.pdf
   ```

**That's it!** No GPU, no 3GB installation, just works.

---

## Alternative: Skip Nougat Entirely

If Nougat proves too slow/expensive, you could:

1. **Use Claude Vision API** directly
   - Send PDF pages as images to Claude
   - Let Claude extract text + describe figures
   - Simpler, but less accurate for equations

2. **Use PyMuPDF only** (current fallback)
   - Your existing code already works
   - Just won't have intelligent figure extraction
   - Good enough for many use cases

Would you like me to set up the Hugging Face API integration so you can test it?
