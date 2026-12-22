# ⚡ Multi-Provider AI Toolkit

### A Unified Generative AI Platform for Text, Structured Outputs, Image Generation & Multimodal AI

A multi-provider Generative AI application built with Python and Streamlit, integrating Google Gemini, Groq, Cloudflare Workers AI, and optional OpenAI.

[🚀 Launch Live App](https://multi-modelaitoolkit-nbmet9dbybhnyrvbhqmrlq.streamlit.app/) · [▶ Watch Video Walkthrough](https://drive.google.com/drive/u/0/folders/1luSM0hVWk5zt-UQiDu3T7d1bK8CQp7n3) · [⭐ GitHub Repository](https://github.com/Deepvejpara/Multi-Model_AI_Toolkit)

---

## 🚀 Application

Experience the deployed application:

[**Launch Multi-Provider AI Toolkit**](https://multi-modelaitoolkit-nbmet9dbybhnyrvbhqmrlq.streamlit.app/)

The application provides a unified workspace where users can switch between supported AI providers, configure models, and experiment with different Generative AI capabilities.

---

## 🎬 Video Walkthrough

Want to see the project in action?

[**▶ Watch the Video Walkthrough (Google Drive)**](https://drive.google.com/drive/u/0/folders/1luSM0hVWk5zt-UQiDu3T7d1bK8CQp7n3)

The walkthrough demonstrates the application's interface, its core features, and practical AI workflows.

---

## ✨ Key Features

The application currently contains six integrated modules.

### 1. 💬 WhatsApp Reply Assistant

Generate context-aware WhatsApp replies using AI.

- Generate three different reply suggestions.
- Analyze incoming message sentiment.
- Customize relationship and communication tone.
- Generate responses in English, Hindi, Gujarati, and Hinglish.
- Supports streaming responses.

### 2. 🧱 Structured JSON Generator

Generate structured synthetic datasets using LLMs.

- Describe the dataset and required fields.
- Configure the number of records.
- Generate schema-validated JSON.
- Convert generated datasets into Pandas DataFrames.
- Download results in JSON and CSV formats.

### 3. 📝 Notes Quiz Maker

Transform study materials into interactive quizzes.

- Generate multiple-choice questions from study notes.
- Customize the number of questions.
- Generate explanations for correct answers.
- Interactive answer selection.
- Automatic scoring and performance evaluation.

### 4. 🎨 Chained Story Image Creator

Generate illustrated stories using a chained AI workflow.

- Generate structured story plans.
- Maintain consistent character descriptions.
- Create multiple illustrated scenes.
- Generate images using Cloudflare Workers AI (FLUX.1 schnell).
- Save checkpoints and resume interrupted workflows.
- Generate a downloadable HTML storybook.

### 5. 👁️ Vision AI & Invoice Extractor

Explore multimodal AI capabilities with image and document understanding.

- Image description and analysis.
- Document understanding and question answering.
- Image comparison.
- Automated invoice information extraction.
- Batch invoice processing.
- Pydantic-based arithmetic validation.
- Human-review fallback for inconsistent invoice data.

### 6. 📊 API Call Log & Analytics

Monitor AI provider performance and API usage.

- Track API calls automatically.
- Monitor provider and model usage.
- Analyze token consumption.
- Measure response latency.
- Estimate API costs.
- Monitor retries and success rates.
- Review recent API call logs.

---

## 🧠 Supported AI Providers

| Provider              | Integration           | Purpose                       |
| --------------------- | --------------------- | ----------------------------- |
| Google Gemini         | Google GenAI API      | Text, JSON, and vision        |
| Groq                  | OpenAI-compatible API | Fast LLM inference and vision |
| Cloudflare Workers AI | Workers AI API        | FLUX.1 image generation       |
| OpenAI                | OpenAI API            | Optional text and vision      |

Provider availability depends on API credentials, model availability, and provider limits.

---

## 🏗️ Technology Stack

| Category               | Technologies          |
| ---------------------- | --------------------- |
| Programming Language   | Python                |
| Frontend               | Streamlit             |
| AI Integration         | Gemini, Groq, OpenAI  |
| Image Generation       | Cloudflare Workers AI |
| Data Validation        | Pydantic v2           |
| Data Processing        | Pandas                |
| Image Processing       | Pillow                |
| Visualization          | Matplotlib            |
| Environment Management | Python-dotenv         |
| Experimentation        | Jupyter Notebook      |
| Version Control        | Git & GitHub          |

---

## 🔄 Project Architecture

```text
                  USER
                    |
                    v
             STREAMLIT UI
                    |
                    v
          PROVIDER / MODEL SELECTOR
                    |
                    v
            UNIFIED LLM CLIENT
              (llm_client.py)
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Gemini    Groq      OpenAI
          |         |         |
          +---------+---------+
                    |
                    v
          STRUCTURED VALIDATION
               (schemas.py)
                    |
          +---------+---------+
          |         |         |
          v         v         v
        JSON     Vision    Responses
          |         |
          v         v
       RESULTS   INVOICE DATA
                    |
                    v
             CSV TELEMETRY
                    |
                    v
             ANALYTICS UI

        Cloudflare Workers AI
                    |
                    v
             IMAGE GENERATION
                    |
                    v
              STORYBOOK
```

---

## 📁 Project Structure

```text
Multi-Model_AI_Toolkit/
│
├── app.py
├── llm_client.py
├── schemas.py
├── story_chain.py
├── terminal_chat.py
│
├── GenAI_PR2.ipynb
├── requirements.txt
├── .env.example
├── .gitignore
│
├── calls_log.csv
│
├── data/
│   ├── sample_whatsapp_messages.json
│   ├── sample_study_notes.txt
│   ├── invoices/
│   └── vision_samples/
│
└── screenshots/
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Deepvejpara/Multi-Model_AI_Toolkit.git

cd Multi-Model_AI_Toolkit
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows (Command Prompt):**

```cmd
venv\Scripts\activate.bat
```

**Windows (PowerShell):**

```powershell
venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file from the provided template.

```bash
cp .env.example .env
```

On Windows Command Prompt:

```cmd
copy .env.example .env
```

Add your API credentials to `.env`.

| Environment Variable    | Provider          |
| ----------------------- | ----------------- |
| `GEMINI_API_KEY`        | Google Gemini     |
| `GROQ_API_KEY`          | Groq              |
| `CLOUDFLARE_API_TOKEN`  | Cloudflare        |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare        |
| `OPENAI_API_KEY`        | OpenAI (Optional) |

API credentials can be obtained from:

- [Google AI Studio](https://aistudio.google.com/)
- [Groq Console](https://console.groq.com/)
- [Cloudflare Dashboard](https://dash.cloudflare.com/)
- [OpenAI Platform](https://platform.openai.com/)

**Important:** Never upload your actual `.env` file or expose API credentials publicly.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 🛡️ Reliability & Validation

This project incorporates several techniques to make AI outputs more reliable.

- **Pydantic v2:** Validates structured AI-generated responses.
- **Automatic retries:** Handles failed structured-output attempts.
- **Custom validators:** Checks invoice calculations and arithmetic consistency.
- **Checkpointing:** Allows interrupted story-generation workflows to resume.
- **Fallback handling:** Preserves extracted invoice information for human review.
- **CSV telemetry:** Records provider performance and API usage.

---

## 🔬 Learning Outcomes

This project explores practical applications of:

- Multi-provider LLM integration.
- Prompt engineering and structured prompting.
- JSON mode and schema-constrained generation.
- Pydantic validation and retry mechanisms.
- Multimodal AI and computer vision.
- AI-powered document processing.
- Chained AI workflows.
- API performance monitoring.
- Streamlit application development.

---

## 🔐 Privacy & Responsible AI

- Use synthetic data for experimentation.
- Never upload confidential documents or personal information.
- Keep API credentials in environment variables.
- Review AI-generated outputs before using them in real-world workflows.
- Provider data-handling and retention policies may differ.

---

## 👨‍💻 Author

**Deep Vejpara**

Generative AI & Data Science Enthusiast

- GitHub: [@Deepvejpara](https://github.com/Deepvejpara)
- Project: [Multi-Model AI Toolkit](https://github.com/Deepvejpara/Multi-Model_AI_Toolkit)
- Live Application: [Streamlit Deployment](https://multi-modelaitoolkit-nbmet9dbybhnyrvbhqmrlq.streamlit.app/)

---

## ⭐ Support

If you find this project interesting, consider giving the repository a star!

Contributions, suggestions, and feedback are welcome.

---

\<p align="center">
&#x20; Built with ❤️ using Python, Streamlit & Generative AI.
\</p>
