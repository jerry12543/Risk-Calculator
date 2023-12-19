from draggable_plot import Plot
import securities

microsoft = securities.Stock("MSFT")
range = microsoft.get_quote_info(["52 Week Range"])
low, high = range.split()[0], range.split()[2]

a = Plot("MSFT")