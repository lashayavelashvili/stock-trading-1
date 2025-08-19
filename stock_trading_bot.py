#!/usr/bin/env python3
"""
Stock Analysis Trading Bot
Pulls daily stock prices, calculates moving averages, gets AI trading suggestions,
and logs everything to CSV.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import csv
import os
from datetime import datetime, timedelta
import requests
import json
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class StockTradingBot:
    def __init__(self, openai_api_key, tickers=None):
        """
        Initialize the trading bot
        
        Args:
            openai_api_key (str): Your OpenAI API key
            tickers (list): List of stock tickers to analyze
        """
        self.openai_api_key = openai_api_key
        self.tickers = tickers or ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'NVDA']
        self.csv_filename = f'trading_recommendations_{datetime.now().strftime("%Y%m%d")}.csv'
        self.openai_url = "https://api.openai.com/v1/chat/completions"
        
    def fetch_stock_data(self, ticker, period='60d'):
        """
        Fetch stock data for a given ticker
        
        Args:
            ticker (str): Stock ticker symbol
            period (str): Time period for data ('60d' for 60 days)
            
        Returns:
            pd.DataFrame: Stock data with OHLCV
        """
        try:
            logger.info(f"Fetching data for {ticker}")
            stock = yf.Ticker(ticker)
            data = stock.history(period=period)
            
            if data.empty:
                logger.warning(f"No data found for {ticker}")
                return None
                
            return data
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {str(e)}")
            return None
    
    def calculate_moving_averages(self, data):
        """
        Calculate 10-day and 30-day moving averages
        
        Args:
            data (pd.DataFrame): Stock price data
            
        Returns:
            pd.DataFrame: Data with moving averages added
        """
        if data is None or len(data) < 30:
            logger.warning("Insufficient data for moving averages")
            return data
            
        data['MA_10'] = data['Close'].rolling(window=10).mean()
        data['MA_30'] = data['Close'].rolling(window=30).mean()
        
        return data
    
    def prepare_analysis_data(self, ticker, data):
        """
        Prepare data summary for AI analysis
        
        Args:
            ticker (str): Stock ticker
            data (pd.DataFrame): Stock data with moving averages
            
        Returns:
            dict: Summary data for analysis
        """
        if data is None or len(data) < 30:
            return None
            
        latest = data.iloc[-1]
        prev_day = data.iloc[-2] if len(data) > 1 else latest
        week_ago = data.iloc[-5] if len(data) >= 5 else latest
        
        # Calculate additional metrics
        volatility = data['Close'].pct_change().std() * np.sqrt(252)  # Annualized volatility
        rsi = self.calculate_rsi(data['Close'])
        
        analysis_data = {
            'ticker': ticker,
            'current_price': round(latest['Close'], 2),
            'previous_close': round(prev_day['Close'], 2),
            'week_ago_price': round(week_ago['Close'], 2),
            'ma_10': round(latest['MA_10'], 2),
            'ma_30': round(latest['MA_30'], 2),
            'volume': int(latest['Volume']),
            'high_52w': round(data['High'].max(), 2),
            'low_52w': round(data['Low'].min(), 2),
            'volatility': round(volatility * 100, 2),
            'rsi': round(rsi, 2),
            'price_change_1d': round(((latest['Close'] - prev_day['Close']) / prev_day['Close']) * 100, 2),
            'price_change_1w': round(((latest['Close'] - week_ago['Close']) / week_ago['Close']) * 100, 2),
            'ma_signal': 'bullish' if latest['MA_10'] > latest['MA_30'] else 'bearish'
        }
        
        return analysis_data
    
    def calculate_rsi(self, prices, period=14):
        """
        Calculate Relative Strength Index (RSI)
        
        Args:
            prices (pd.Series): Close prices
            period (int): RSI period
            
        Returns:
            float: RSI value
        """
        try:
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi.iloc[-1]
        except:
            return 50.0  # Neutral RSI if calculation fails
    
    def get_ai_trading_suggestion(self, analysis_data):
        """
        Get trading suggestion from OpenAI API
        
        Args:
            analysis_data (dict): Stock analysis data
            
        Returns:
            str: Trading recommendation
        """
        if not analysis_data:
            return "No recommendation - insufficient data"
            
        prompt = f"""
        Analyze the following stock data for {analysis_data['ticker']} and provide a weekly trading suggestion:

        Current Price: ${analysis_data['current_price']}
        Previous Close: ${analysis_data['previous_close']}
        Week Ago Price: ${analysis_data['week_ago_price']}
        10-Day MA: ${analysis_data['ma_10']}
        30-Day MA: ${analysis_data['ma_30']}
        Volume: {analysis_data['volume']:,}
        52W High: ${analysis_data['high_52w']}
        52W Low: ${analysis_data['low_52w']}
        Volatility: {analysis_data['volatility']}%
        RSI: {analysis_data['rsi']}
        1-Day Change: {analysis_data['price_change_1d']}%
        1-Week Change: {analysis_data['price_change_1w']}%
        MA Signal: {analysis_data['ma_signal']}

        Please provide:
        1. A clear trading recommendation (BUY/HOLD/SELL)
        2. Target price range for the week
        3. Brief reasoning (2-3 sentences max)
        4. Risk level (LOW/MEDIUM/HIGH)

        Keep the response concise and actionable.
        """
        
        try:
            headers = {
                'Authorization': f'Bearer {self.openai_api_key}',
                'Content-Type': 'application/json'
            }
            
            payload = {
                'model': 'gpt-4o-mini',  # Using GPT-4o mini as GPT-5 mini isn't available yet
                'messages': [
                    {'role': 'system', 'content': 'You are a professional stock analyst providing concise trading recommendations.'},
                    {'role': 'user', 'content': prompt}
                ],
                'max_tokens': 300,
                'temperature': 0.3
            }
            
            response = requests.post(self.openai_url, headers=headers, json=payload, timeout=30)
            response.raise_for_status()
            
            result = response.json()
            recommendation = result['choices'][0]['message']['content'].strip()
            
            logger.info(f"AI recommendation received for {analysis_data['ticker']}")
            return recommendation
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request error for {analysis_data['ticker']}: {str(e)}")
            return f"API Error - Unable to get recommendation"
        except Exception as e:
            logger.error(f"Error getting AI suggestion for {analysis_data['ticker']}: {str(e)}")
            return f"Error - Unable to get recommendation"
    
    def log_to_csv(self, ticker, analysis_data, recommendation):
        """
        Log data and recommendation to CSV file
        
        Args:
            ticker (str): Stock ticker
            analysis_data (dict): Stock analysis data
            recommendation (str): AI trading recommendation
        """
        fieldnames = [
            'timestamp', 'ticker', 'current_price', 'previous_close', 
            'ma_10', 'ma_30', 'volume', 'volatility', 'rsi',
            'price_change_1d', 'price_change_1w', 'ma_signal',
            'high_52w', 'low_52w', 'recommendation'
        ]
        
        # Create file with headers if it doesn't exist
        file_exists = os.path.isfile(self.csv_filename)
        
        try:
            with open(self.csv_filename, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                
                # Prepare row data
                row_data = {
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'ticker': ticker,
                    'recommendation': recommendation.replace('\n', ' ').replace(',', ';')  # Clean recommendation text
                }
                
                # Add analysis data if available
                if analysis_data:
                    row_data.update({k: v for k, v in analysis_data.items() if k in fieldnames})
                
                writer.writerow(row_data)
                
            logger.info(f"Data logged to {self.csv_filename} for {ticker}")
            
        except Exception as e:
            logger.error(f"Error logging to CSV for {ticker}: {str(e)}")
    
    def run_analysis(self):
        """
        Run the complete analysis for all tickers
        """
        logger.info(f"Starting analysis for tickers: {', '.join(self.tickers)}")
        
        results = []
        
        for ticker in self.tickers:
            try:
                logger.info(f"Processing {ticker}...")
                
                # Fetch stock data
                stock_data = self.fetch_stock_data(ticker)
                if stock_data is None:
                    continue
                
                # Calculate moving averages
                stock_data = self.calculate_moving_averages(stock_data)
                
                # Prepare analysis data
                analysis_data = self.prepare_analysis_data(ticker, stock_data)
                if analysis_data is None:
                    continue
                
                # Get AI recommendation
                recommendation = self.get_ai_trading_suggestion(analysis_data)
                
                # Log to CSV
                self.log_to_csv(ticker, analysis_data, recommendation)
                
                results.append({
                    'ticker': ticker,
                    'data': analysis_data,
                    'recommendation': recommendation
                })
                
                # Add delay to avoid rate limiting
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Error processing {ticker}: {str(e)}")
                continue
        
        # Print summary
        self.print_summary(results)
        logger.info(f"Analysis complete. Results saved to {self.csv_filename}")
        
        return results
    
    def print_summary(self, results):
        """
        Print a summary of all recommendations
        
        Args:
            results (list): List of analysis results
        """
        print("\n" + "="*80)
        print("STOCK ANALYSIS SUMMARY")
        print("="*80)
        
        for result in results:
            data = result['data']
            recommendation = result['recommendation']
            
            print(f"\n{data['ticker']} - ${data['current_price']}")
            print(f"Change: {data['price_change_1d']}% (1D), {data['price_change_1w']}% (1W)")
            print(f"MA Signal: {data['ma_signal'].upper()}, RSI: {data['rsi']}")
            print(f"Recommendation: {recommendation[:100]}{'...' if len(recommendation) > 100 else ''}")
            print("-" * 40)

def main():
    """
    Main function to run the trading bot
    """
    # Configuration
    OPENAI_API_KEY = "your-openai-api-key-here"  # Replace with your actual API key
    TICKERS = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'NVDA']  # Customize your tickers
    
    # Validate API key
    if OPENAI_API_KEY == "your-openai-api-key-here":
        print("ERROR: Please set your OpenAI API key in the OPENAI_API_KEY variable")
        print("You can get an API key from: https://platform.openai.com/api-keys")
        return
    
    # Initialize and run bot
    try:
        bot = StockTradingBot(OPENAI_API_KEY, TICKERS)
        results = bot.run_analysis()
        
        print(f"\nAnalysis completed successfully!")
        print(f"Results saved to: {bot.csv_filename}")
        print(f"Log file: trading_bot.log")
        
    except Exception as e:
        logger.error(f"Error running trading bot: {str(e)}")
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
