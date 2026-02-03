import ollama
import os
import re
from typing import Union, Tuple, List
from selenium import webdriver
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time


from playsound import playsound
from pathlib import Path
import tempfile
import requests

def play_notification_sound(type):
    # Try using a default system sound
    if type==0:
        playsound(str(Path('/System/Library/Sounds/Funk.aiff')))  # macOS, success
    if type==1:
        playsound(str(Path('/System/Library/Sounds/Tink.aiff')))  # macOS, fail
    if type==2:
        playsound(str(Path('/System/Library/Sounds/Frog.aiff')))  # macOS, load new info


#--------------------------- News agent -----------------------------------
# pip install webdriver-manager
# two conditions need to satisfy: 1. vpn installed 2. news can be reached using vpn

def get_news_titles():
    # Configure Chrome options
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

    # Universal driver setup that works with all versions
    try:
        # Try Selenium 4.x syntax first
        from selenium.webdriver.chrome.service import Service as ChromeService
        driver = webdriver.Chrome(
            service=ChromeService(ChromeDriverManager().install()),
            options=chrome_options
        )
    except TypeError:
        # Fall back to Selenium 3.x syntax if 4.x fails
        driver = webdriver.Chrome(
            executable_path=ChromeDriverManager().install(),
            options=chrome_options
        )

    try:
        driver.get("https://www.bbc.com/business")  #("https://www.bbc.com/business") https://hk.finance.yahoo.com
        time.sleep(3)

        # Scroll to load more content
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Extract titles
        titles = []
        for element in driver.find_elements(By.CSS_SELECTOR, 'a'):
            text = element.text.strip()
            if text and len(text) > 5:
                titles.append(text)

        # Remove duplicates
        seen = set()
        unique_titles = [x for x in titles if not (x in seen or seen.add(x))]
        play_notification_sound(2)  # Play sound for new info
        return unique_titles

    finally:
        driver.quit()

# Run and print results
titles = get_news_titles()
filtered_titles = [title for title in titles if len(title.split()) >= 4]
# Print results
for i, title in enumerate(filtered_titles, 1):
    print(f"{i}. {title}")

all_titles_string = "\n".join(filtered_titles)  # Join with newlines



#--------------------------- News agent -----------------------------------

# Disable proxies for Ollama
#os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
#client = ollama.Client(
#    host='http://localhost:11434',
#    timeout=30
#)

#deepseek-r1:1.5b
#llama3.2:latest



def ask_ollama(
    input_content: str,
    system_prompt: str = "You are a helpful AI assistant to read news titles with different languages. You can help me to distill the most important 3 news in terms of financial impact from all the titles I give. The news are separated by number, and some texts are not news",
    model: str = "llama3.2:latest", #"deepseek-r1:1.5b",
    show_think: bool = False,  # New parameter to control think output
    timeout: int = 50
) -> Union[str, Tuple[str, str]]:
    """
    Query an Ollama model with control over think section display.
    Args:
        input_content: User's question/input
        system_prompt: System role prompt
        model: Model name
        show_think: Whether to include/return think sections
        print_log: Whether to print the response
        timeout: Request timeout in seconds
    Returns:
        str if show_think=False, tuple of (response, think_text) if show_think=True
    """
    # Configure proxy-free connection
    os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
    client = ollama.Client(host='http://localhost:11434', timeout=timeout)

    # Get model response
    response = client.chat(
        model=model,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': input_content}
        ]
    )
    full_response = response['message']['content']

    # Extract think content
    think_texts = re.findall(r'<think>(.*?)</think>', full_response, flags=re.DOTALL)
    think_text = "\n".join(think_texts).strip()

    # Clean response (always remove think tags)
    clean_response = re.sub(r'<think>.*?</think>', '', full_response, flags=re.DOTALL).strip()
    clean_response = re.sub(r'<think\s*/>', '', clean_response).strip()  # Remove empty <think/>
    play_notification_sound(0)

    return (clean_response, think_text) if show_think else clean_response

response = ask_ollama(all_titles_string)
print(response)





#--------------------------- Stock Market Info -----------------------------
import numpy as np
import efinance as ef
import pandas as pd
from typing import Dict
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from mplfinance.original_flavor import candlestick_ohlc # financial data visualization

#股票代码
stock_code = '600520'
freq = 1
one_stock = ef.stock.get_quote_history(stock_code) #,klt=freq) # get single stock historical data
all_stock = ef.stock.get_realtime_quotes() # get all stock in most recent date


# select only 1 year, 5 year?
one_stock_select = one_stock[one_stock['日期'] >= (datetime.now() - pd.DateOffset(years=1)).strftime('%Y-%m-%d')]





#-------------
# plot:
df = pd.DataFrame(one_stock_select)

df['日期'] = pd.to_datetime(df['日期'])  # Convert to datetime first
df['日期_num'] = df['日期'].apply(lambda x: mdates.date2num(x))  # Correct conversion for candlestick

# Calculate moving averages (3-day and 5-day)
df['MA3'] = df['收盘'].rolling(window=3).mean()
df['MA5'] = df['收盘'].rolling(window=5).mean()

# Calculate MACD
exp12 = df['收盘'].ewm(span=12, adjust=False).mean()
exp26 = df['收盘'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp12 - exp26
df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Calculate RSI
delta = df['收盘'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

# Create subplots
fig = plt.figure(figsize=(20, 20))
grid = plt.GridSpec(4, 1, hspace=0.2, height_ratios=[3, 1, 1, 1])

# Subplot 1: Candlestick with Moving Averages
ax1 = plt.subplot(grid[0])
candlestick_ohlc(ax1, df[['日期_num', '开盘', '最高', '最低', '收盘']].values, width=0.6, colorup='r', colordown='g')
ax1.plot(df['日期_num'], df['MA3'], label='3 day average', color='blue', linestyle='--')
ax1.plot(df['日期_num'], df['MA5'], label='5 day average', color='orange', linestyle='--')
ax1.set_title('三佳科技 (600520) - K线图与均线')
ax1.legend()
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))


# Subplot 3: MACD
ax3 = plt.subplot(grid[2], sharex=ax1)
ax3.plot(df['日期_num'], df['MACD'], label='MACD', color='blue')
ax3.plot(df['日期_num'], df['Signal'], label='signal', color='red')
ax3.axhline(0, color='black', linestyle='--')
ax3.set_title('MACD')
ax3.legend()

# Subplot 4: RSI
ax4 = plt.subplot(grid[3], sharex=ax1)
ax4.plot(df['日期_num'], df['RSI'], label='RSI', color='purple')
ax4.axhline(70, color='red', linestyle='--', label='Over buy (>70)')
ax4.axhline(30, color='green', linestyle='--', label='Over sell (<30)')
ax4.set_title('RSI (14 days)')
ax4.legend()

# Format x-axis
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



