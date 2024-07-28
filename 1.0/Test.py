from draggable_plot import Plot
import securities

microsoft = securities.Stock("MSFT")
year_range = microsoft.get_quote_info()["52 Week Range"]
price = microsoft.get_price
low = float(year_range.split()[0])
high = float(year_range.split()[2])
points = {low: 25, high: 25, float(microsoft.get_price()): 100}

Plot("MSFT",  x_range = (low*.9, high*1.1), points = points)