# 📊 SalesGPT — AI Sales Intelligence Assistant

SalesGPT is an AI-powered sales analytics assistant built using:

- LangChain
- LangGraph (agent workflow)
- OpenAI GPT-4o
- Gradio UI
- Custom Python tools
- External APIs (Exchange Rate + Tavily Search)
- Memory-based checkpointing

---

## 🚀 Features

### 📈 Sales Intelligence Tools
- Total sales analysis
- Top customers identification
- Top products analysis
- Regional performance breakdown

### 🔮 Forecasting
- Simple monthly sales forecasting using historical averages

### 💱 Currency Conversion
- Live exchange rates using open.er-api.com

### 🌐 Market Intelligence
- Optional Tavily-powered web search for market/news insights

### 🧠 AI Agent Workflow
- LangGraph-based tool routing
- Conditional execution (tool vs response)
- Memory persistence per session

### 💬 Chat Interface
- Built with Gradio
- Multi-session support
- Example prompts included

---

## 🏗️ Architecture

User → Gradio UI → LangGraph Agent → LLM (GPT-4o)
                                ↘
                             Tools Layer
 (Sales Analytics | Forecast | FX API | Search)

---

## ⚙️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt