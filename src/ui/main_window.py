# src/ui/main_window.py
import tkinter as tk
from tkinter import ttk
from .register_tab import RegisterTab
from .manage_tab import ManageTab
from .auth_tab import AuthTab

class MainWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ thống xác thực sinh trắc học - MFA")
        self.root.geometry("1100x800")
        
        self.tab_control = ttk.Notebook(self.root)
        
        # Initialize tabs
        self.register_tab = RegisterTab(self.tab_control)
        self.auth_tab = AuthTab(self.tab_control)
        self.manage_tab = ManageTab(self.tab_control)
        
        # Add tabs to notebook
        self.tab_control.add(self.register_tab.frame, text='Đăng ký')
        self.tab_control.add(self.auth_tab.frame, text='Xác thực')
        self.tab_control.add(self.manage_tab.frame, text='Quản lý user')
        
        self.tab_control.pack(expand=1, fill="both")