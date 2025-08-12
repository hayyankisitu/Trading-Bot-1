import os
import pytz
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
from alpaca.data import StockHistoricalDataClient, TimeFrame
from alpaca.data.requests import StockBarsRequest
from transformers import PegasusTokenizer, PegasusForConditionalGeneration, pipeline
from bs4 import BeautifulSoup
import re

# Configuration
CLOSE_AT_END_OF_DAY = False  # Set to True to close positions daily as per original requirement
RISK_PER_TRADE = 0.01  # 1% of portfolio per trade
STOP_LOSS_MULTIPLIER = 1.5  # ATR multiplier for stop loss
TAKE_PROFIT_MULTIPLIER = 2.5  # ATR multiplier for take profit
MIN_SENTIMENT = 0.65  # Minimum sentiment score to trade
MIN_ARTICLES = 3  # Minimum articles required to consider trade
ATR_PERIOD = 14  # Period for Average True Range calculation

class NewsSentimentAnalyzer:
    """Improved news scraping, summarization, and sentiment analysis pipeline"""
    
    def __init__(self, tickers):
        self.tickers = tickers
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.exclude_list = ['maps', 'policies', 'preferences', 'accounts', 'support']
        
        # Load models
        self.summarization_tokenizer = PegasusTokenizer.from_pretrained(
            "human-centered-summarization/financial-summarization-pegasus"
        )
        self.summarization_model = PegasusForConditionalGeneration.from_pretrained(
            "human-centered-summarization/financial-summarization-pegasus"
        )
        self.sentiment_pipeline = pipeline(
            "sentiment-analysis", 
            model="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
        )
    
    def _search_news_links(self, ticker):
        """Search for news links using Google with proper headers"""
        search_url = f'https://www.google.com/search?q=yahoo+finance+{ticker}&tbm=nws'
        try:
            r = requests.get(search_url, headers=self.headers, timeout=10)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, 'html.parser')
            return [a['href'] for a in soup.find_all('a', href=True)]
        except Exception as e:
            print(f"Error searching news for {ticker}: {str(e)}")
            return []

    def _clean_urls(self, urls):
        """Filter out unwanted URLs with improved regex"""
        cleaned = []
        for url in urls:
            if 'https://' in url and not any(exc in url for exc in self.exclude_list):
                match = re.search(r'(https?://[^\s&]+)', url)
                if match:
                    cleaned.append(match.group(1))
        return list(set(cleaned))

    def _scrape_article(self, url):
        """Robust article scraping with error handling"""
        try:
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract main content
            article_text = ' '.join([p.get_text(strip=True) 
                                   for p in soup.find_all('p')])
            return article_text[:10000]  # Limit to 10k characters
        except Exception as e:
            print(f"Error scraping {url}: {str(e)}")
            return ""

    def _summarize(self, text):
        """Generate summary with error handling and truncation"""
        if not text.strip():
            return ""
        try:
            inputs = self.summarization_tokenizer(
                text, 
                max_length=1024, 
                truncation=True, 
                return_tensors="pt"
            )
            summary_ids = self.summarization_model.generate(
                inputs["input_ids"],
                max_length=128,
                num_beams=5,
                early_stopping=True
            )
            return self.summarization_tokenizer.decode(
                summary_ids[0], 
                skip_special_tokens=True
            )
        except Exception as e:
            print(f"Summarization error: {str(e)}")
            return text[:500]  # Fallback to first 500 characters

    def analyze_tickers(self):
        """Run full analysis pipeline for all tickers"""
        results = {}
        
        for ticker in self.tickers:
            try:
                # Step 1: Fetch and clean URLs
                raw_urls = self._search_news_links(ticker)
                cleaned_urls = self._clean_urls(raw_urls)
                
                # Step 2: Scrape and summarize articles
                articles = [self._scrape_article(url) for url in cleaned_urls]
                summaries = [self._summarize(article) for article in articles]
                
                # Step 3: Sentiment analysis
                sentiments = self.sentiment_pipeline(summaries) if summaries else []
                
                # Aggregate results
                results[ticker] = {
                    'num_articles': len(summaries),
                    'summaries': summaries,
                    'sentiments': sentiments,
                    'avg_score': self._calculate_avg_score(sentiments)
                }
            except Exception as e:
                print(f"Error processing {ticker}: {str(e)}")
                results[ticker] = {
                    'num_articles': 0,
                    'summaries': [],
                    'sentiments': [],
                    'avg_score': 0
                }
        
        return results

    def _calculate_avg_score(self, sentiments):
        """Calculate weighted average sentiment score"""
        if not sentiments:
            return 0
            
        total = 0
        for s in sentiments:
            # Convert sentiment to numerical value
            if s['label'] == 'positive':
                total += s['score']
            elif s['label'] == 'negative':
                total -= s['score']
        return total / len(sentiments)


class TradingBot:
    """Alpaca trading bot with ATR-based position management"""
    
    def __init__(self, api_key, secret_key):
        self.trading_client = TradingClient(api_key, secret_key, paper=True)
        self.data_client = StockHistoricalDataClient(api_key, secret_key)
        self.eastern = pytz.timezone('US/Eastern')
        self.position_size_cache = {}
        self.atr_cache = {}
        self.last_refresh = datetime.min
        
    def is_market_open(self):
        """Check if market is currently open"""
        clock = self.trading_client.get_clock()
        return clock.is_open
    
    def should_run_eod(self):
        """Check if it's end of trading day (3:45 PM ET)"""
        now = datetime.now(self.eastern)
        return now.time() >= time(15, 45)  # 3:45 PM ET
    
    def refresh_cache(self):
        """Refresh ATR and position size cache daily"""
        now = datetime.now(self.eastern)
        if (now - self.last_refresh).days >= 1:
            print("Refreshing ATR and position size cache")
            self.atr_cache = {}
            self.position_size_cache = {}
            self.last_refresh = now
    
    def get_current_price(self, symbol):
        """Get current market price"""
        trade = self.trading_client.get_latest_trade(symbol)
        return trade.price
    
    def get_portfolio_equity(self):
        """Get current portfolio equity value"""
        account = self.trading_client.get_account()
        return float(account.equity)
    
    def calculate_atr(self, symbol, period=ATR_PERIOD):
        """Calculate Average True Range for volatility-based stops"""
        if symbol in self.atr_cache:
            return self.atr_cache[symbol]
        
        end_date = datetime.now(self.eastern)
        start_date = end_date - timedelta(days=period * 2)
        
        request_params = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Day,
            start=start_date,
            end=end_date
        )
        
        try:
            bars = self.data_client.get_stock_bars(request_params)
            df = bars.df
            
            # Calculate True Range
            df['prev_close'] = df['close'].shift(1)
            df['tr1'] = df['high'] - df['low']
            df['tr2'] = abs(df['high'] - df['prev_close'])
            df['tr3'] = abs(df['low'] - df['prev_close'])
            df['tr'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
            
            # Calculate ATR
            atr = df['tr'].tail(period).mean()
            self.atr_cache[symbol] = atr
            return atr
        except Exception as e:
            print(f"Error calculating ATR for {symbol}: {str(e)}")
            return None
    
    def calculate_position_size(self, symbol, entry_price, atr):
        """Calculate position size based on risk parameters and volatility"""
        cache_key = f"{symbol}_{entry_price}"
        if cache_key in self.position_size_cache:
            return self.position_size_cache[cache_key]
        
        equity = self.get_portfolio_equity()
        risk_amount = equity * RISK_PER_TRADE
        risk_per_share = atr * STOP_LOSS_MULTIPLIER
        
        # Minimum position size check
        position_size = max(round(risk_amount / risk_per_share, 3), 0)
        self.position_size_cache[cache_key] = position_size
        return position_size
    
    def place_bracket_order(self, symbol, side, entry_price, atr, num_articles):
        """Place order with ATR-based take profit and stop loss"""
        stop_distance = atr * STOP_LOSS_MULTIPLIER
        profit_distance = atr * TAKE_PROFIT_MULTIPLIER
        
        if side == OrderSide.BUY:
            take_profit_price = round(entry_price + profit_distance, 2)
            stop_loss_price = round(entry_price - stop_distance, 2)
        else:  # SELL (short)
            take_profit_price = round(entry_price - profit_distance, 2)
            stop_loss_price = round(entry_price + stop_distance, 2)
        
        position_size = self.calculate_position_size(symbol, entry_price, atr)
        
        if position_size <= 0:
            print(f"Skipping {symbol} - position size too small")
            return None
        
        order_data = MarketOrderRequest(
            symbol=symbol,
            qty=position_size,
            side=side,
            time_in_force=TimeInForce.GTC,  # Good 'Til Cancelled
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=take_profit_price),
            stop_loss=StopLossRequest(stop_price=stop_loss_price)
        )
        
        try:
            order = self.trading_client.submit_order(order_data)
            
            # Print trade details
            print(f"\nTrade Executed: {symbol}")
            print(f"Articles Analyzed: {num_articles}")
            print(f"Entry Price: ${entry_price:.2f}")
            print(f"Take Profit: ${take_profit_price:.2f}")
            print(f"Stop Loss: ${stop_loss_price:.2f}")
            print(f"Position Size: {position_size} shares")
            print(f"ATR: ${atr:.2f}")
            
            return order
        except Exception as e:
            print(f"Error placing order for {symbol}: {str(e)}")
            return None
    
    def close_all_positions(self):
        """Close all open positions at market price"""
        print("\nClosing all positions...")
        positions = self.trading_client.get_all_positions()
        
        for position in positions:
            symbol = position.symbol
            qty = float(position.qty)
            side = OrderSide.SELL if float(position.qty) > 0 else OrderSide.BUY
            
            order_data = MarketOrderRequest(
                symbol=symbol,
                qty=abs(qty),
                side=side,
                time_in_force=TimeInForce.DAY
            )
            
            try:
                self.trading_client.submit_order(order_data)
                print(f"Closed {qty} shares of {symbol}")
            except Exception as e:
                print(f"Error closing {symbol}: {str(e)}")
    
    def calculate_daily_pnl(self):
        """Calculate and print daily P&L"""
        account = self.trading_client.get_account()
        pnl = float(account.equity) - float(account.last_equity)
        print(f"\nDaily P&L: ${pnl:.2f}")
        return pnl
    
    def execute_strategy(self, sentiment_data):
        """Execute trading strategy based on sentiment analysis"""
        for symbol, data in sentiment_data.items():
            try:
                # Skip if not enough data or weak sentiment
                if data['num_articles'] < MIN_ARTICLES or abs(data['avg_score']) < MIN_SENTIMENT:
                    continue
                
                # Determine trade direction
                side = OrderSide.BUY if data['avg_score'] > 0 else OrderSide.SELL
                
                # Get current price and ATR
                current_price = self.get_current_price(symbol)
                atr = self.calculate_atr(symbol)
                
                if atr is None or atr <= 0:
                    print(f"Skipping {symbol} - invalid ATR")
                    continue
                
                # Place bracket order
                self.place_bracket_order(
                    symbol, 
                    side, 
                    current_price,
                    atr,
                    data['num_articles']
                )
            except Exception as e:
                print(f"Trading error for {symbol}: {str(e)}")


def main():
    # Configuration
    APCA_API_KEY_ID = os.getenv('APCA_API_KEY_ID')
    APCA_API_SECRET_KEY = os.getenv('APCA_API_SECRET_KEY')
    TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'ETH', 'BTC']
    
    # Initialize components
    analyzer = NewsSentimentAnalyzer(TICKERS)
    bot = TradingBot(APCA_API_KEY_ID, APCA_API_SECRET_KEY)
    last_eod_date = None
    
    print("Starting trading bot...")
    print(f"Risk Parameters: {RISK_PER_TRADE*100}% risk per trade")
    print(f"Stop Loss: {STOP_LOSS_MULTIPLIER} x ATR")
    print(f"Take Profit: {TAKE_PROFIT_MULTIPLIER} x ATR")
    print(f"Minimum Articles: {MIN_ARTICLES}")
    print(f"Minimum Sentiment: {MIN_SENTIMENT}")
    print(f"Close Positions Daily: {CLOSE_AT_END_OF_DAY}")
    
    try:
        # Main trading loop
        while True:
            current_time = datetime.now(bot.eastern)
            print(f"\nCurrent Time: {current_time.strftime('%Y-%m-%d %H:%M:%S ET')}")
            
            # Refresh cache daily
            bot.refresh_cache()
            
            if bot.is_market_open():
                # End of day routine
                if bot.should_run_eod() and current_time.date() != last_eod_date:
                    print("\nEnd of Day Processing")
                    bot.calculate_daily_pnl()
                    
                    if CLOSE_AT_END_OF_DAY:
                        bot.close_all_positions()
                    
                    last_eod_date = current_time.date()
                    print("Sleeping until next market day...")
                    
                    # Sleep until next market open
                    clock = bot.trading_client.get_clock()
                    next_open = clock.next_open.astimezone(bot.eastern)
                    sleep_seconds = (next_open - current_time).total_seconds() + 60
                    time.sleep(sleep_seconds)
                    continue
                
                # Analyze sentiment and trade
                print("Analyzing market sentiment...")
                sentiment_data = analyzer.analyze_tickers()
                bot.execute_strategy(sentiment_data)
            else:
                print("Market is closed. Waiting...")
                
                # Sleep until market opens
                clock = bot.trading_client.get_clock()
                next_open = clock.next_open.astimezone(bot.eastern)
                sleep_seconds = (next_open - current_time).total_seconds() + 60
                print(f"Sleeping for {sleep_seconds/3600:.2f} hours until market open")
                time.sleep(sleep_seconds)
                continue
            
            # Wait before next run
            sleep_minutes = 30
            print(f"Sleeping for {sleep_minutes} minutes")
            time.sleep(sleep_minutes * 60)
            
    except KeyboardInterrupt:
        print("\nBot terminated by user")
    finally:
        # Ensure all positions are closed at exit if configured
        if CLOSE_AT_END_OF_DAY and bot.is_market_open():
            bot.close_all_positions()
            bot.calculate_daily_pnl()


if __name__ == "__main__":
    main()