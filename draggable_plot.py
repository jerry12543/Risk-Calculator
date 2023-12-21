#derrived from: https://github.com/yuma-m/matplotlib-draggable-plot/blob/master/draggable_plot.py

import math
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent

class Plot:
    def __init__(self, title, x_range = (0,100),  y_range = (0, 100), points = {}):
        self.figure, self.axes, self.line = None, None, None
        self.dragging_point = None
        self.points = points
        self.init_plot(title, x_range, y_range)
    def init_plot(self, title, x_range, y_range):
        self.figure = plt.figure(title, facecolor = "black")
        axes = plt.subplot(1, 1, 1)

        axes.set_facecolor("black")
        
        axes.spines['top'].set_color("grey")
        axes.spines['right'].set_color("grey")
        axes.spines['bottom'].set_color("white")
        axes.spines['left'].set_color("white")

        axes.set_xlim(x_range[0], x_range[1])
        axes.set_ylim(y_range[0], y_range[1])

        axes.grid(color = "grey", linewidth = 0.4, which="both")
        
        axes.xaxis.label.set_color("white")
        axes.yaxis.label.set_color("white")
        axes.tick_params(axis='x', colors='grey')
        axes.tick_params(axis='y', colors='grey') 

        self.axes = axes

        self._update_plot()

        self.figure.canvas.mpl_connect('button_press_event', self._on_click)
        self.figure.canvas.mpl_connect('button_release_event', self._on_release)
        self.figure.canvas.mpl_connect('motion_notify_event', self._on_motion)
        plt.show()

    def _get_points():
        i = 0
    
    def _update_plot(self):
        if not self.points:
            if not self.line:
                self.line, = self.axes.plot([],[],"")
            else:
                self.line.set_data([], [])
        else:
            x, y = zip(*sorted(self.points.items()))
            if not self.line:
                self.line, = self.axes.plot(x,y,"b", marker = "o", markersize = 2)
            else:
                self.line.set_data(x,y)
        self.figure.canvas.draw()

    def _add_point(self, x, y=None):
        if isinstance(x, MouseEvent):
            x, y = int(x.xdata), int(x.ydata)
        self.points[x] = y
        return x, y
    
    def _remove_point(self, x, _):
        if x in self.points:
            self.points.pop(x)
    
    def _find_neighbor_point(self, event):
        u""" Find point around mouse position
        :rtype: ((int, int)|None)
        :return: (x, y) if there are any point around mouse else None
        """
        distance_threshold = 3.0
        nearest_point = None
        min_distance = math.sqrt(2 * (100 ** 2))
        for x, y in self.points.items():
            distance = math.hypot(event.xdata - x, event.ydata - y)
            if distance < min_distance:
                min_distance = distance
                nearest_point = (x, y)
        if min_distance < distance_threshold:
            return nearest_point
        return None

    def _on_click(self, event):
        u""" callback method for mouse click event

        :type event: MouseEvent
        """
        # left click
        if event.button == 1 and event.inaxes in [self.axes]:
            point = self._find_neighbor_point(event)
            if point:
                self.dragging_point = point
            else:
                self._add_point(event)
            self._update_plot()
        # right click
        elif event.button == 3 and event.inaxes in [self.axes]:
            point = self._find_neighbor_point(event)
            if point:
                self._remove_point(*point)
                self._update_plot()
    def _on_release(self, event):
        u""" callback method for mouse release event

        :type event: MouseEvent
        """
        if event.button == 1 and event.inaxes in [self.axes] and self.dragging_point:
            self.dragging_point = None
            self._update_plot()
    
    def _on_motion(self, event):
        u""" callback method for mouse motion event

        :type event: MouseEvent
        """
        if not self.dragging_point:
            return
        if event.xdata is None or event.ydata is None:
            return
        self._remove_point(*self.dragging_point)
        self.dragging_point = self._add_point(event)
        self._update_plot()

if __name__ == "__main__":
    plot = Plot("MSFT")