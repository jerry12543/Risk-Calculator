from selenium import webdriver
import requests
from bs4 import BeautifulSoup
import pandas as pd

#file has the html classes of each element on YF website
import YF_HTML_ELEMENTS as yf_elements
import get_data

class Stock:
    def __init__ (self, ticker):
        url = yf_elements.url.format(ticker)
        response = requests.get(url)
        soup = BeautifulSoup(response.content, "html.parser")

        self.ticker = ticker
        self.name = soup.find(class_ = yf_elements.name)
        self.price = get_data.stock_price(ticker, soup)
    def get_ticker(self):
        return self.ticker
    def get_name(self):
        return self.name
    def get_price(self):
        self.price = get_data.stock_price(self.get_ticker())
        return self.price
    def get_quote_info(self):
        self.quote_info = get_data.table_data(self.ticker)
        return self.quote_info