# Multimodal AI Invoice Assistant

A Python research prototype for invoice OCR, Spanish speech recognition and document-grounded question answering. Developed as a Systems Engineering academic project; adapted here as a freelance portfolio demonstration.

## Features
- Invoice number, date and total extraction with OpenCV and Tesseract.
- Spanish speech transcription with Faster-Whisper.
- TF-IDF top-3 document retrieval and extractive XLM-RoBERTa QA with abstention.
- Streamlit demo for image extraction, audio transcription and text questions.
- Original evaluation notebook and archived aggregate experiment results.

## Architecture

```mermaid
flowchart LR
  A[Invoice image] --> B[OpenCV + Tesseract]
  C[Spanish audio] --> D[Faster-Whisper]
  D --> E[TF-IDF retrieval]
  F[Text question] --> E
  G[Knowledge base] --> E
  E --> H[XLM-RoBERTa QA]
  B --> I[Human review]
  H --> I
```

## Recorded academic evaluation

These are archived results supplied with the original project, not a new benchmark of the Streamlit demo.

| Metric | Result |
|---|---:|
| OCR field accuracy | 97.5% |
| Fully correct invoices | 95% |
| Invoice total accuracy | 100% |
| Original audio mean WER (lower is better) | 4.17% |
| Retrieval recall@3, original audio | 100% |
| QA exact match, original audio | 25% |
| QA token F1, original audio | 63.26% |
| End-to-end success | 8/10 |

The QA and end-to-end results did not meet the original pilot targets. The system must not be used for autonomous billing. The original evaluation covered 40 invoice images, four unique recordings and ten integrated cases.

![OCR evaluation](results/grafica_ocr.png)

## Quick start

Use Python 3.10 or 3.11. Install Tesseract OCR (English language data) and make sure `tesseract --version` works in your terminal. On Ubuntu: `sudo apt install tesseract-ocr`. On Windows, install Tesseract and add its installation directory to PATH.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first audio or QA request downloads model weights and requires internet access. CPU execution may be slow. Upload `data/demo_invoice.png`, or ask `¿Qué recargo genera el pago tardío?` using the synthetic demo knowledge base. The UI exposes individual stages; the full evaluation and integrated billing calculation remain in the original notebook.

## Repository layout

- `app.py`: interactive demo
- `src/`: OCR, ASR and QA modules adapted from the notebook
- `data/`: new synthetic demonstration data
- `notebooks/`: academic evaluation notebook, cleared of saved outputs
- `results/`: aggregate recorded metrics and charts
- `tests/`: lightweight OCR parsing tests

Run `python -m unittest discover -s tests` after installing dependencies.

## Reproducing the original benchmark

The original notebook expects `Insumos_Semana15.zip` containing the original course datasets and recordings. Place it beside the notebook and run from that directory, or upload it when prompted in Colab. Those original inputs are intentionally not included in this public package; the demo does not require them. Obtain authorization before sharing course materials or personal recordings. The synthetic demo data is not the benchmark dataset.

## Limitations and verification

The OCR parser targets the invoice format used in the academic exercise (FV number, DD/MM/YYYY date, integer monetary amounts). It is not a general-purpose invoice parser. The extractive reader can return incomplete answers and its abstention threshold is not a calibrated probability. The UI is a new adaptation and has not been end-to-end tested with downloaded models. No automatic payment or customer data processing is enabled.

## Credits and licensing

Academic project; uses OpenCV, Tesseract, Faster-Whisper, scikit-learn, Streamlit and `deepset/xlm-roberta-base-squad2`. Third-party components retain their respective licenses. No new open-source license is asserted for the academic materials; confirm ownership and permissions before public redistribution.

## Author

Didier Peñaranda Díaz — Systems Engineering student, Colombia. GitHub: [didier019](https://github.com/didier019).
