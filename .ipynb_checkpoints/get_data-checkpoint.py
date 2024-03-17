from selenium import webdriver
import requests
from bs4 import BeautifulSoup
import pandas as pd

#file has the html classes of each element on YF website
import YF_HTML_ELEMENTS as yf_elements

def stock_price(ticker, soup: BeautifulSoup = None):
    if soup is None:  
        url = yf_elements.url.format(ticker)
        response = requests.get(url)
        soup = BeautifulSoup(response.content, "html.parser")
    price_element = soup.find(class_ = yf_elements.price)
    return price_element.text

#returns dictionary of table data {'Previous Close': , 'Open': , 'Bid':, 'Ask':, "Day's Range":, '52 Week Range': , 'Volume':, 'Avg. Volume': , 'Market Cap':, 'Beta (5Y Monthly)':, 'PE Ratio (TTM)':, 'EPS (TTM)':, 'Earnings Date':, 'Forward Dividend & Yield':, 'Ex-Dividend Date':, '1y Target Est':}
def table_data(ticker, soup: BeautifulSoup = None):
    if soup is None:  
        url = yf_elements.url.format(ticker)
        response = requests.get(url)
        soup = BeautifulSoup(response.content, "html.parser")
    table = soup.find(class_=yf_elements.table1)
    data = {}
    for row in table.find_all("tr"):
        rowData = row.find_all("td")
        data[rowData[0].text] = rowData[1].text
    table = soup.find(class_=yf_elements.table2)
    for row in table.find_all("tr"):
        rowData = row.find_all("td")
        data[rowData[0].text] = rowData[1].text
    return data
def options_data(ticker):
    
    