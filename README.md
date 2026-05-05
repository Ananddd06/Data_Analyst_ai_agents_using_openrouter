# AI Data Analyst Agent

An intelligent data analysis tool powered by AI that lets you upload CSV files and ask questions in plain English. Built with Streamlit and OpenRouter API using the GLM-4.5 model.

## Overview

This project implements an AI-powered data analyst that can understand natural language questions about your data and automatically generate insights, visualizations, and detailed explanations. It uses a multi-agent architecture with specialized AI agents for planning and explaining analysis results.

## Features

- **CSV Upload**: Upload any CSV file for instant analysis
- **Natural Language Queries**: Ask questions in plain English without writing code
- **Automatic Data Preprocessing**: Smart date detection and parsing
- **AI-Powered Query Planning**: Planner agent converts questions into executable analysis plans
- **Dynamic Visualizations**: Automatic chart generation (bar, line, pie charts)
- **AI-Generated Insights**: Explainer agent provides business-friendly interpretations
- **Export Results**: Download analysis results as CSV
- **Interactive UI**: Clean, responsive Streamlit interface

## Architecture

The application uses a two-agent system:

### 1. Planner Agent
- Analyzes the dataset schema and user question
- Generates a structured JSON analysis plan
- Determines appropriate operations (grouping, filtering, aggregation)
- Selects optimal chart types for visualization

### 2. Explainer Agent
- Interprets the analysis results
- Generates business-friendly insights
- Highlights key trends and patterns
- Provides actionable recommendations

### Data Processing Pipeline
1. **Upload**: User uploads CSV file
2. **Preprocessing**: Automatic date column detection and feature engineering
3. **Schema Analysis**: Extract column types and sample values
4. **Planning**: AI generates analysis plan based on user question
5. **Execution**: Python/Pandas executes the plan
6. **Visualization**: Generate appropriate charts
7. **Explanation**: AI provides insights and recommendations

## Setup

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install streamlit pandas matplotlib seaborn python-dotenv openai tabulate
   ```

4. Create a `.env` file with your OpenRouter API key:
   ```
   OPENROUTER_API_KEY=your_api_key_here
   OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
   ```

5. Run the app:
   ```bash
   streamlit run app.py
   ```

## Usage

1. **Upload Data**: Click "Upload CSV file" and select your dataset
2. **Preview**: Review data summary, column types, and statistics
3. **Ask Questions**: Type natural language questions like:
   - "Which product had the highest sales last year?"
   - "Show me revenue by region"
   - "What's the average order value by category?"
   - "Compare sales between 2023 and 2024"
4. **View Results**: Get instant visualizations, data tables, and AI insights
5. **Export**: Download results as CSV for further analysis

## Supported Analysis Types

- **Aggregations**: Sum, mean, count, max, min
- **Grouping**: Single or multiple column grouping
- **Filtering**: Date ranges, value comparisons, text matching
- **Time Series**: Automatic year/month extraction from dates
- **Comparisons**: Cross-category and time-based comparisons

## Tech Stack

- **Frontend**: Streamlit
- **AI Model**: GLM-4.5-Air (via OpenRouter) - Free tier available
- **Data Processing**: Pandas
- **Visualization**: Matplotlib, Seaborn
- **API Client**: OpenAI Python SDK (compatible with OpenRouter)

## Key Components

### `app.py`
Main application file containing:
- `call_planner_llm()`: Planner agent for query understanding
- `call_explainer_llm()`: Explainer agent for insight generation
- `preprocess_dates()`: Automatic date feature engineering
- `run_analysis_plan()`: Executes analysis plans using Pandas
- `generate_chart()`: Creates visualizations based on data
- Streamlit UI components

### `.env`
Configuration file for API credentials:
- `OPENROUTER_API_KEY`: Your OpenRouter API key
- `OPENROUTER_BASE_URL`: OpenRouter API endpoint

## Example Questions

**Sales Analysis:**
- "What were the top 5 products by revenue?"
- "Show monthly sales trends for 2024"

**Customer Insights:**
- "Which region has the most customers?"
- "What's the average order value by customer segment?"

**Comparative Analysis:**
- "Compare Q1 vs Q2 performance"
- "Which category grew the most year-over-year?"

**Trend Analysis:**
- "Show revenue trends over time"
- "What's the monthly growth rate?"

## Screenshots of the Streamlit Website 

<img width="1680" height="948" alt="images1" src="https://github.com/user-attachments/assets/9f0bc7e1-8f8e-436a-be16-d02e94ed6db1" />
<img width="1680" height="965" alt="images2" src="https://github.com/user-attachments/assets/51eb4cf4-c912-4c9c-9dc0-49178b9b9308" />
<img width="1680" height="553" alt="images3" src="https://github.com/user-attachments/assets/d90ab9f0-260d-47cc-b187-de52d93e26e0" />
