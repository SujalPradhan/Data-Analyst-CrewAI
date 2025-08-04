from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import tempfile
import os
from pathlib import Path
from crew_manager import OptimizedDataAnalystCrew
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Data Analyst Agent API",
    description="AI-powered data analysis using CrewAI",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/")
async def analyze_data(file: UploadFile = File(...)):
    """
    Main API endpoint that accepts a question.txt file and returns analysis results.
    
    Returns:
        JSON array: [<int>, <string>, <float>, <base64-image>]
    """
    try:
        # Validate file
        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="File must be a .txt file")
        
        # Read file content
        content = await file.read()
        question_text = content.decode('utf-8').strip()
        
        if not question_text:
            raise HTTPException(status_code=400, detail="Question file cannot be empty")
        
        logger.info(f"Processing question: {question_text[:100]}...")
        
        analyst = OptimizedDataAnalystCrew()
        result = await analyst.process_question(question_text)

        # Validate result format
        if not isinstance(result, list) or len(result) != 4:
            raise HTTPException(
                status_code=500, 
                detail="Invalid result format from analysis agents"
            )
        
        logger.info("Analysis completed successfully")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Data Analyst API is running"}

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Data Analyst Agent API",
        "endpoint": "/api/",
        "method": "POST",
        "input": "multipart form with question.txt file",
        "output": "JSON array with 4 elements"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)