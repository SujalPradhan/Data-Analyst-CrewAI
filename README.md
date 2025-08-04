# Data Analyst Agent API using CrewAI

A comprehensive AI-powered data analysis system that accepts natural language questions and returns structured analysis results with visualizations. Built with FastAPI, CrewAI, and Google Gemini **without LangChain dependencies**.

## 🎯 Features

- **Multi-source Data Loading**: Web scraping, PDF extraction, DuckDB queries, image OCR
- **AI-powered Analysis**: Natural language question understanding using CrewAI agents
- **Statistical Analysis**: Correlation, regression, and descriptive statistics
- **Automated Visualizations**: Scatterplots with regression lines as base64-encoded images
- **Structured Output**: Returns exactly 4-element JSON arrays `[int, string, float, base64-image]`
- **Direct Google AI Integration**: Uses Google Generative AI directly without LangChain dependencies
- **Rate-limited**: Configured for Google Gemini free tier usage

## 🏗️ Architecture

The system uses CrewAI to orchestrate specialized agents with a custom DirectGeminiClient:

1. **QuestionClassifierAgent**: Analyzes questions and identifies data sources
2. **DataLoaderAgent**: Routes to appropriate data loading specialists
3. **AnalysisAgent**: Performs statistical analysis
4. **VisualizationAgent**: Generates charts and plots
5. **ResponseFormatterAgent**: Formats final JSON response

**Key Innovation**: Custom `DirectGeminiClient` provides LangChain-compatible interface without requiring `langchain_google_genai` dependency.

## 📋 Requirements

- Python 3.11+
- Google Gemini API key (free tier supported)
- Optional: Docker and Docker Compose

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <repository-url>
cd data-analyst-agent-api
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment Configuration

```bash
# Copy the template and edit with your API key
cp .env.template .env
# Edit .env and add your Google API key:
# GOOGLE_API_KEY=your_google_api_key_here

# Or export it as an environment variable:
export GOOGLE_API_KEY=your_google_api_key_here
```

**Get your Google API key**: Visit [Google AI Studio](https://makersuite.google.com/app/apikey) to get your free API key.

### 3. Run the API

```bash
python main.py
```

The API will be available at `http://localhost:8000`

### 4. Test the Implementation

```bash
# Test the DirectGeminiClient without langchain_google_genai
python test_no_langchain.py

# Create a test question file
echo "Analyze data from a CSV and create a scatterplot with regression line" > question.txt

# Test the API
python test_client.py --question question.txt
```

## 🔧 No-LangChain Architecture

This implementation avoids `langchain_google_genai` dependency by using:

- **DirectGeminiClient**: Custom client that directly uses `google-generativeai` library
- **LangChain Compatibility Layer**: Provides all necessary methods (`invoke`, `_call`, `ainvoke`) that CrewAI expects
- **Async Support**: Full async/await support with proper error handling and retries
- **Rate Limiting**: Built-in exponential backoff for Google API rate limits

**Benefits**:
- ✅ Reduced dependencies and potential version conflicts
- ✅ Direct control over API calls and error handling  
- ✅ Better performance (no middleware layers)
- ✅ Easier debugging and maintenance
- ✅ Full compatibility with CrewAI agents

## 🐳 Docker Deployment

### Build and Run

```bash
# Build the image
docker build -t data-analyst-api .

# Run with Docker Compose
docker-compose up -d
```

### Environment Variables for Docker

Create a `.env` file with:

```bash
GOOGLE_API_KEY=your_google_api_key_here
APP_ENV=production
LOG_LEVEL=INFO
```

## 📝 API Usage

### Endpoint

- **URL**: `POST /api/`
- **Input**: Multipart form with `question.txt` file
- **Output**: JSON array with 4 elements

### Example Request

```python
import requests

files = {'file': ('question.txt', open('question.txt', 'rb'), 'text/plain')}
response = requests.post('http://localhost:8000/api/', files=files)
result = response.json()
print(result)  # [1, "Analysis shows...", 0.485782, "data:image/png;base64,..."]
```

### Example using curl

```bash
curl -X POST "http://localhost:8000/api/" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@question.txt"
```

## 📊 Supported Data Sources

### 1. Web Pages (URLs)
```text
Extract data from Wikipedia table at https://en.wikipedia.org/wiki/List_of_largest_cities
```

### 2. DuckDB SQL Queries
```text
Execute: SELECT * FROM 'data.csv' LIMIT 100
```

### 3. Embedded CSV Data
```text
Analyze this data:
Name,Age,Score
Alice,25,85.5
Bob,30,78.2
```

### 4. PDF Documents (if available)
```text
Extract data from the PDF at /path/to/document.pdf
```

### 5. Image OCR (if available)
```text
Extract data from chart image at /path/