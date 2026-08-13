# main.py
"""
Main Entry Point for Interactive Tabletop Control Dashboard.
Task 2 - Modern PySide6 Desktop Interface.
"""

import sys
import os

# Add src/ directory to Python path if executing from main.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication
from dashboard import InteractiveTabletopDashboard


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Interactive Tabletop")
    app.setOrganizationName("Tabletop Interactive")

    window = InteractiveTabletopDashboard()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
