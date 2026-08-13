# dashboard_styles.py
"""
QSS Stylesheet and Design Tokens for Interactive Tabletop Dashboard.
Futuristic, high-end dark UI theme inspired by modern control centers.
"""

NAVY_BG = "#090b10"
CARD_BG = "#131726"
CARD_BORDER = "#232a42"
ACCENT_PURPLE = "#7c4dff"
ACCENT_BLUE = "#6c5ce7"
ACCENT_CYAN = "#00d2ff"
SUCCESS_GREEN = "#00e676"
WARNING_YELLOW = "#ffd600"
SPECIAL_ORANGE = "#ff9100"
DANGER_RED = "#ff1744"
TEXT_WHITE = "#ffffff"
TEXT_MUTED = "#94a3b8"
TEXT_DIM = "#64748b"

MAIN_STYLESHEET = """
/* Global Window Base */
QMainWindow, QDialog {
    background-color: #090b10;
    color: #ffffff;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
}

QWidget {
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    color: #e2e8f0;
}

/* Scroll Area */
QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    border: none;
    background: #0d101a;
    width: 8px;
    margin: 0px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: #272f48;
    min-height: 20px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #4834d4;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* Sidebar styling */
#SidebarWidget {
    background-color: #0c0f1a;
    border-right: 1px solid #1c2237;
}

#SidebarTitle {
    font-size: 16px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.5px;
}

#SidebarSubtitle {
    font-size: 11px;
    font-weight: 500;
    color: #00d2ff;
    letter-spacing: 1px;
    text-transform: uppercase;
}

#NavButton {
    background-color: transparent;
    border: none;
    border-radius: 8px;
    color: #94a3b8;
    font-size: 13px;
    font-weight: 600;
    text-align: left;
    padding: 10px 16px;
    margin: 2px 8px;
}

#NavButton:hover {
    background-color: #1a2035;
    color: #ffffff;
}

#NavButton[selected="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #8a2be2);
    color: #ffffff;
    font-weight: 700;
    border-left: 3px solid #00d2ff;
}

#ExitNavButton {
    background-color: rgba(255, 23, 68, 0.1);
    border: 1px solid rgba(255, 23, 68, 0.3);
    border-radius: 8px;
    color: #ff5252;
    font-size: 13px;
    font-weight: 600;
    padding: 10px 16px;
    margin: 8px;
}

#ExitNavButton:hover {
    background-color: #ff1744;
    color: #ffffff;
}

/* Top Header Bar */
#TopBarWidget {
    background-color: #0d101c;
    border-bottom: 1px solid #1c2237;
    padding: 6px 16px;
}

#AppTitleHeader {
    font-size: 18px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 1px;
}

#AppSubtitleHeader {
    font-size: 11px;
    color: #00d2ff;
    font-weight: 600;
}

/* Cards */
#DashboardCard {
    background-color: #131726;
    border: 1px solid #232a42;
    border-radius: 12px;
}

#DashboardCard:hover {
    border: 1px solid #3c3275;
}

#CardTitle {
    font-size: 13px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

#CardValue {
    font-size: 16px;
    font-weight: 700;
    color: #ffffff;
}

#CardSubtext {
    font-size: 11px;
    color: #94a3b8;
}

/* Status Indicator Dot */
.StatusDotGreen {
    background-color: #00e676;
    border-radius: 5px;
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
}

.StatusDotRed {
    background-color: #ff1744;
    border-radius: 5px;
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
}

.StatusDotYellow {
    background-color: #ffd600;
    border-radius: 5px;
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
}

/* Status Badges */
#BadgeActive {
    background-color: rgba(0, 230, 118, 0.15);
    border: 1px solid #00e676;
    color: #00e676;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 10px;
    font-weight: 700;
}

#BadgeDisabled {
    background-color: rgba(148, 163, 184, 0.1);
    border: 1px solid #64748b;
    color: #64748b;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 10px;
    font-weight: 700;
}

/* Action Buttons */
QPushButton {
    background-color: #1c2237;
    border: 1px solid #323b5c;
    border-radius: 6px;
    color: #ffffff;
    font-size: 12px;
    font-weight: 600;
    padding: 8px 14px;
}

QPushButton:hover {
    background-color: #262f4d;
    border-color: #485685;
}

QPushButton:pressed {
    background-color: #151929;
}

QPushButton#PrimaryButton {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #8a2be2);
    border: 1px solid #9c88ff;
    color: #ffffff;
    font-weight: 700;
}

QPushButton#PrimaryButton:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7d5fff, stop:1 #9c88ff);
    border-color: #00d2ff;
}

QPushButton#DangerButton {
    background-color: rgba(255, 23, 68, 0.2);
    border: 1px solid #ff1744;
    color: #ff5252;
    font-weight: 700;
}

QPushButton#DangerButton:hover {
    background-color: #ff1744;
    color: #ffffff;
}

QPushButton#AccentButton {
    background-color: rgba(0, 210, 255, 0.15);
    border: 1px solid #00d2ff;
    color: #00d2ff;
    font-weight: 600;
}

QPushButton#AccentButton:hover {
    background-color: #00d2ff;
    color: #090b10;
    font-weight: 700;
}

/* ComboBox */
QComboBox {
    background-color: #1a2033;
    border: 1px solid #2d3757;
    border-radius: 6px;
    color: #ffffff;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
}

QComboBox:hover {
    border-color: #6c5ce7;
}

QComboBox::drop-down {
    border: none;
    width: 20px;
}

QComboBox QAbstractItemView {
    background-color: #131726;
    border: 1px solid #2d3757;
    selection-background-color: #6c5ce7;
    selection-color: #ffffff;
    color: #ffffff;
    padding: 4px;
}

/* Activity Log List */
QListWidget {
    background-color: #0d101a;
    border: 1px solid #1c2237;
    border-radius: 8px;
    padding: 6px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 11px;
    color: #e2e8f0;
}

QListWidget::item {
    padding: 4px 8px;
    border-bottom: 1px solid #141929;
}

QListWidget::item:hover {
    background-color: #171d30;
}

/* Key Shortcut Badge */
#KeyBadge {
    background-color: #1c2338;
    border: 1px solid #364166;
    border-radius: 4px;
    color: #00d2ff;
    font-family: 'Consolas', monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 8px;
}

/* Bottom Status Bar */
#StatusBarWidget {
    background-color: #080a0f;
    border-top: 1px solid #191f33;
    padding: 4px 16px;
}

#StatusText {
    font-size: 11px;
    color: #94a3b8;
    font-weight: 500;
}
"""
