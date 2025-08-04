import os
import json
import base64
import io
import re
import asyncio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
from typing import Any, Dict, List, Optional
from crewai_tools import BaseTool
from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup
import duckdb
import tempfile
import logging

# Import optional dependencies with fallbacks
try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

logger = logging.getLogger(__name__)

class PDFExtractorTool(BaseTool):
    name: str = "PDF Data Extractor"
    description: str = "Extract structured data from PDF documents"
    
    def _run(self, pdf_path: str) -> pd.DataFrame:
        """Extract data from PDF file"""
        try:
            if not pdf_path or not os.path.exists(pdf_path):
                logger.error(f"PDF file not found: {pdf_path}")
                return pd.DataFrame()
                
            if PDFPLUMBER_AVAILABLE:
                return self._extract_with_pdfplumber(pdf_path)
            elif PYMUPDF_AVAILABLE:
                return self._extract_with_pymupdf(pdf_path)
            else:
                logger.error("No PDF extraction library available")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"PDF extraction failed: {e}")
            return pd.DataFrame()
    
    def _extract_with_pdfplumber(self, pdf_path: str) -> pd.DataFrame:
        """Extract using pdfplumber"""
        import pdfplumber
        
        all_data = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    if table:
                        df = pd.DataFrame(table[1:], columns=table[0])
                        all_data.append(df)
        
        return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()
    
    def _extract_with_pymupdf(self, pdf_path: str) -> pd.DataFrame:
        """Extract using PyMuPDF"""
        doc = fitz.open(pdf_path)
        text_data = []
        
        for page in doc:
            text = page.get_text()
            # Simple table detection - look for tab-separated or space-separated data
            lines = text.split('\n')
            for line in lines:
                if '\t' in line or len(line.split()) > 2:
                    text_data.append(line.split('\t') if '\t' in line else line.split())
        
        if text_data:
            return pd.DataFrame(text_data[1:], columns=text_data[0])
        return pd.DataFrame()

class WebScraperTool(BaseTool):
    name: str = "Web Data Scraper"
    description: str = "Extract structured data from web pages"
    
    def _run(self, url: str) -> pd.DataFrame:
        """Scrape data from web page"""
        try:
            if not url or not url.startswith(('http://', 'https://')):
                logger.error(f"Invalid URL provided: {url}")
                return pd.DataFrame()
                
            if PLAYWRIGHT_AVAILABLE:
                return asyncio.run(self._scrape_with_playwright(url))
            else:
                return self._scrape_with_requests(url)
        except Exception as e:
            logger.error(f"Web scraping failed: {e}")
            return pd.DataFrame()
    
    async def _scrape_with_playwright(self, url: str) -> pd.DataFrame:
        """Scrape using Playwright"""
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            
            try:
                await page.goto(url, wait_until='networkidle')
                
                # Look for tables
                tables = await page.query_selector_all('table')
                
                for table in tables:
                    rows = await table.query_selector_all('tr')
                    data = []
                    
                    for row in rows:
                        cells = await row.query_selector_all('td, th')
                        row_data = []
                        for cell in cells:
                            text = await cell.text_content()
                            row_data.append(text.strip())
                        if row_data:
                            data.append(row_data)
                    
                    if data:
                        await browser.close()
                        return pd.DataFrame(data[1:], columns=data[0])
                
            finally:
                await browser.close()
        
        return pd.DataFrame()
    
    def _scrape_with_requests(self, url: str) -> pd.DataFrame:
        """Scrape using requests + BeautifulSoup"""
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        tables = soup.find_all('table')
        
        for table in tables:
            rows = table.find_all('tr')
            data = []
            
            for row in rows:
                cells = row.find_all(['td', 'th'])
                row_data = [cell.get_text(strip=True) for cell in cells]
                if row_data:
                    data.append(row_data)
            
            if data:
                return pd.DataFrame(data[1:], columns=data[0])
        
        return pd.DataFrame()

class DuckDBExecutorTool(BaseTool):
    name: str = "DuckDB SQL Executor"
    description: str = "Execute SQL queries on DuckDB with support for remote data"
    
    def _run(self, query: str) -> pd.DataFrame:
        """Execute SQL query using DuckDB"""
        try:
            if not query or not query.strip():
                logger.error("Empty SQL query provided")
                return pd.DataFrame()
                
            conn = duckdb.connect(':memory:')
            
            # Install and load httpfs for remote file access
            conn.execute("INSTALL httpfs;")
            conn.execute("LOAD httpfs;")
            
            # Execute query
            result = conn.execute(query).fetchdf()
            conn.close()
            
            return result
            
        except Exception as e:
            logger.error(f"DuckDB execution failed: {e}")
            return pd.DataFrame()

class ImageOCRTool(BaseTool):
    name: str = "Image OCR Data Extractor"
    description: str = "Extract structured data from images using OCR"
    
    def _run(self, image_path: str) -> pd.DataFrame:
        """Extract data from image using OCR"""
        try:
            if not OCR_AVAILABLE:
                raise Exception("OCR dependencies not available")
            
            # Open and process image
            image = Image.open(image_path)
            
            # Extract text using OCR
            text = pytesseract.image_to_string(image)
            
            # Parse text into structured data
            lines = text.strip().split('\n')
            data = []
            
            for line in lines:
                # Split by multiple spaces or tabs
                row = re.split(r'\s{2,}|\t', line.strip())
                if len(row) > 1:  # Only include rows with multiple columns
                    data.append(row)
            
            if data:
                return pd.DataFrame(data[1:], columns=data[0])
            
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
        
        return pd.DataFrame()

class StatisticalAnalyzerTool(BaseTool):
    name: str = "Statistical Data Analyzer"
    description: str = "Perform statistical analysis on datasets"
    
    def _run(self, data_json: str) -> Dict[str, Any]:
        """Perform statistical analysis on dataset"""
        try:
            # Parse input data
            if isinstance(data_json, str):
                data = json.loads(data_json)
            else:
                data = data_json
            
            # Convert to DataFrame if needed
            if isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            elif isinstance(data, list):
                df = pd.DataFrame(data)
            else:
                df = pd.DataFrame(data)
            
            # Perform analysis
            results = {}
            
            # Basic statistics
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                # Correlation analysis
                corr_matrix = df[numeric_cols].corr()
                results['correlation'] = float(corr_matrix.iloc[0, 1])
                results['correlation_matrix'] = corr_matrix.to_dict()
                
                # Linear regression if applicable
                try:
                    from scipy import stats
                    x = df[numeric_cols[0]].dropna()
                    y = df[numeric_cols[1]].dropna()
                    
                    if len(x) > 1 and len(y) > 1:
                        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                        results['regression'] = {
                            'slope': float(slope),
                            'intercept': float(intercept),
                            'r_value': float(r_value),
                            'r_squared': float(r_value ** 2),
                            'p_value': float(p_value)
                        }
                except ImportError:
                    logger.warning("scipy not available, skipping regression analysis")
            
            # Summary statistics
            results['summary'] = df.describe().to_dict()
            results['shape'] = df.shape
            results['columns'] = list(df.columns)
            
            return results
            
        except Exception as e:
            logger.error(f"Statistical analysis failed: {e}")
            return {'error': str(e)}

class ChartGeneratorTool(BaseTool):
    name: str = "Chart Generator"
    description: str = "Generate data visualizations as base64-encoded images"
    
    def _run(self, chart_config: str) -> str:
        """Generate chart based on configuration"""
        try:
            # Parse configuration
            if isinstance(chart_config, str):
                config = json.loads(chart_config)
            else:
                config = chart_config
            
            # Extract data - no hardcoded defaults to ensure authentic data only
            x_data = config.get('x')
            y_data = config.get('y')
            title = config.get('title', 'Data Visualization')
            xlabel = config.get('xlabel', 'X Axis')
            ylabel = config.get('ylabel', 'Y Axis')
            
            # Validate that actual data is provided
            if x_data is None or y_data is None:
                raise ValueError("Chart configuration must include 'x' and 'y' data arrays")
            
            if not isinstance(x_data, list) or not isinstance(y_data, list):
                raise ValueError("Chart data 'x' and 'y' must be arrays/lists")
            
            if len(x_data) == 0 or len(y_data) == 0:
                raise ValueError("Chart data arrays cannot be empty")
            
            if len(x_data) != len(y_data):
                raise ValueError("Chart data arrays 'x' and 'y' must have the same length")
            
            # Create figure
            plt.figure(figsize=(10, 6))
            
            # Create scatterplot
            plt.scatter(x_data, y_data, alpha=0.7, s=50)
            
            # Add regression line if we have enough points
            if len(x_data) > 1 and len(y_data) > 1:
                # Calculate regression line
                x_array = np.array(x_data)
                y_array = np.array(y_data)
                
                # Remove any NaN values
                mask = ~(np.isnan(x_array) | np.isnan(y_array))
                x_clean = x_array[mask]
                y_clean = y_array[mask]
                
                if len(x_clean) > 1:
                    # Calculate and plot regression line
                    z = np.polyfit(x_clean, y_clean, 1)
                    p = np.poly1d(z)
                    x_line = np.linspace(min(x_clean), max(x_clean), 100)
                    plt.plot(x_line, p(x_line), "r:", linewidth=2, label='Regression Line')
            
            # Customize plot
            plt.title(title, fontsize=14, fontweight='bold')
            plt.xlabel(xlabel, fontsize=12)
            plt.ylabel(ylabel, fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.legend()
            
            # Adjust layout
            plt.tight_layout()
            
            # Save to base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            
            # Check file size and adjust if necessary
            img_data = buffer.getvalue()
            if len(img_data) > 100000:  # 100KB limit
                # Reduce DPI and try again
                plt.clf()
                plt.figure(figsize=(8, 5))
                plt.scatter(x_data, y_data, alpha=0.7, s=30)
                
                if len(x_data) > 1 and len(y_data) > 1:
                    x_array = np.array(x_data)
                    y_array = np.array(y_data)
                    mask = ~(np.isnan(x_array) | np.isnan(y_array))
                    x_clean = x_array[mask]
                    y_clean = y_array[mask]
                    
                    if len(x_clean) > 1:
                        z = np.polyfit(x_clean, y_clean, 1)
                        p = np.poly1d(z)
                        x_line = np.linspace(min(x_clean), max(x_clean), 50)
                        plt.plot(x_line, p(x_line), "r:", linewidth=1.5)
                
                plt.title(title, fontsize=12)
                plt.xlabel(xlabel, fontsize=10)
                plt.ylabel(ylabel, fontsize=10)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                buffer = io.BytesIO()
                plt.savefig(buffer, format='png', dpi=72, bbox_inches='tight')
                buffer.seek(0)
                img_data = buffer.getvalue()
            
            # Encode as base64
            img_base64 = base64.b64encode(img_data).decode('utf-8')
            
            # Clear the plot
            plt.clf()
            plt.close()
            
            return f"data:image/png;base64,{img_base64}"
            
        except Exception as e:
            logger.error(f"Chart generation failed: {e}")
            raise Exception(f"Chart generation failed: {e}")