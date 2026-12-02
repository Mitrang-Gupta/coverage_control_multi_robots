"""Status window: one row per robot showing what it is doing, plus global numbers (UNTESTED).
Needs:  sudo apt install python3-tk   (WSLg shows the window on Windows)"""
import json, threading
import tkinter as tk
from tkinter import ttk
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Dash(Node):
    def __init__(self):
        super().__init__('coverage_dashboard')
        self.msg = None
        self.create_subscription(String, '/coverage/status', self.cb, 10)

    def cb(self, m):
        self.msg = json.loads(m.data)


def main():
    rclpy.init()
    node = Dash()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    root = tk.Tk()
    root.title('Coverage control: what each robot is doing')
    root.geometry('900x560')
    root.configure(bg='#1e1e1e')
    head = tk.Label(root, text='waiting for data...', font=('Consolas', 12, 'bold'), fg='#ffe9a0', bg='#1e1e1e',
                    justify='left', anchor='w')
    head.pack(fill='x', padx=10, pady=(10, 2))
    sub = tk.Label(root, text='', font=('Consolas', 10), fg='#cfcfcf', bg='#1e1e1e', justify='left', anchor='w')
    sub.pack(fill='x', padx=10)
    frame = tk.Frame(root, bg='#1e1e1e'); frame.pack(fill='both', expand=True, padx=10, pady=8)
    labels = []
    for i in range(8):
        sw = tk.Label(frame, text='  ', bg='#444'); sw.grid(row=i, column=0, padx=4, pady=3, sticky='w')
        nm = tk.Label(frame, text=f'r{i}', font=('Consolas', 11, 'bold'), fg='white', bg='#1e1e1e', width=4)
        nm.grid(row=i, column=1, sticky='w')
        st = tk.Label(frame, text='', font=('Consolas', 11), fg='white', bg='#1e1e1e', anchor='w', width=52)
        st.grid(row=i, column=2, sticky='w')
        ps = tk.Label(frame, text='', font=('Consolas', 10), fg='#9a9a9a', bg='#1e1e1e', anchor='w')
        ps.grid(row=i, column=3, sticky='w', padx=8)
        labels.append((sw, st, ps))
    legend = ('Meaning:  SEARCHING = target is in a low-density area, IN PLUME = target is in a dense area,\n'
              'HOLDING = at its target centroid,  AVOIDING = safety filter is pushing it away from a neighbour,\n'
              'LEARNING = first seconds, building the density map from noisy samples.')
    tk.Label(root, text=legend, font=('Consolas', 9), fg='#8fd694', bg='#1e1e1e', justify='left', anchor='w'
             ).pack(fill='x', padx=10, pady=(0, 10))

    def refresh():
        m = node.msg
        if m:
            head.config(text=f"t = {m['t']:6.1f} s    coverage cost H = {m['H']:.4f}    "
                             f"min separation = {m['sep']:.2f} m    map error = {m['rmse']:.3f}")
            c = ' | '.join(f'({a:+.2f},{b:+.2f})' for a, b in m['centers'])
            sub.config(text=f"true plume centres: {c}    learned peak: ({m['peak'][0]:+.2f},{m['peak'][1]:+.2f})")
            for r, (sw, st, ps) in zip(m['robots'], labels):
                sw.config(bg=r['rgb'])
                st.config(text=r['state'], fg='#ff9a6b' if r['avoid'] else 'white')
                ps.config(text=f"pos ({r['x']:+.2f},{r['y']:+.2f})  density {r['dens']:.2f}")
        root.after(300, refresh)

    refresh()
    try:
        root.mainloop()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
