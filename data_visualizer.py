import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.style as mstyle
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
import pandas as pd

class DataVisualizer:
    # Nama di combobox -> nama sebenarnya di matplotlib versi baru
    STYLE_ALIASES = {"seaborn": "seaborn-v0_8"}
    COLORMAP_ALIASES = {"warm": "autumn"}
    DEFAULT_COLORS = ["blue", "red", "green", "orange", "purple", "brown"]

    def __init__(self, root):
        self.root = root
        self.root.title("Data Visualizer - Professional Data Visualization Tool")
        self.root.geometry("1200x800")
        self.root.configure(bg="white")

        # Status bar dibuat lebih dulu agar ruangnya di bawah tidak tergeser
        self.setup_status_bar()
        self.setup_ui()
        self.setup_controls()
        self.setup_data_controls()
        self.setup_theme_controls()
        self.setup_interactive_features()
        self.setup_export_controls()
        self.setup_plot()  # sudah memanggil update_plot() untuk plot awal

        # 5.1 Menu bar dan keyboard shortcuts
        self.create_menu_bar()
        self.setup_keyboard_shortcuts()

        # Tangani tombol close (X) pada jendela
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.update_status("Ready - Load data or use function generator")

    def setup_ui(self):
        # Frame utama
        main_frame = tk.Frame(self.root, bg="white")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Frame untuk kontrol (kiri)
        self.control_frame = tk.Frame(main_frame, bg="lightblue", width=250)
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        self.control_frame.pack_propagate(False)  # Maintain fixed width

        # Frame untuk plot (kanan)
        self.plot_frame = tk.Frame(main_frame, bg="white")
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Judul di control frame
        title_label = tk.Label(
            self.control_frame, 
            text="KONTROL VISUALISASI", 
            font=("Arial", 14, "bold"),
            bg="lightblue"
        )
        title_label.pack(pady=20)

        self.controls_canvas = tk.Canvas(
            self.control_frame,
            bg="lightblue",
            highlightthickness=0
        )
        controls_scrollbar = ttk.Scrollbar(
            self.control_frame,
            orient=tk.VERTICAL,
            command=self.controls_canvas.yview
        )
        self.controls_canvas.configure(yscrollcommand=controls_scrollbar.set)
        controls_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.controls_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.controls_container = tk.Frame(self.controls_canvas, bg="lightblue")
        self.controls_window = self.controls_canvas.create_window(
            (0, 0),
            window=self.controls_container,
            anchor="nw"
        )
        self.controls_container.bind(
            "<Configure>",
            lambda event: self.controls_canvas.configure(
                scrollregion=self.controls_canvas.bbox("all")
            )
        )
        self.controls_canvas.bind(
            "<Configure>",
            lambda event: self.controls_canvas.itemconfigure(
                self.controls_window,
                width=event.width
            )
        )

    def setup_controls(self):
        self.frequency = tk.DoubleVar(value=1.0)
        self.amplitude = tk.DoubleVar(value=1.0)
        self.phase = tk.DoubleVar(value=0.0)
        self.function_type = tk.StringVar(value="sin")
        self.line_color = tk.StringVar(value="blue")
        self.line_style = tk.StringVar(value="-")
        self.line_width = tk.DoubleVar(value=2.0)

        self.freq_value_label = self._add_scale_control(
            "Frekuensi:",
            self.frequency,
            0.1,
            5.0,
            self.on_parameter_change
        )
        self.amp_value_label = self._add_scale_control(
            "Amplitudo:",
            self.amplitude,
            0.1,
            3.0,
            self.on_parameter_change
        )
        self.phase_value_label = self._add_scale_control(
            "Phase (radian):",
            self.phase,
            0.0,
            6.28,
            self.on_parameter_change
        )

        self._add_combo_control(
            "Jenis Fungsi:",
            self.function_type,
            ["sin", "cos", "tan", "exp", "log"],
            self.on_function_change
        )
        self._add_combo_control(
            "Warna Garis:",
            self.line_color,
            ["blue", "red", "green", "orange", "purple", "brown", "pink"],
            self.on_style_change
        )
        self._add_combo_control(
            "Style Garis:",
            self.line_style,
            ["-", "--", "-.", ":", "o-", "s-", "^-"],
            self.on_style_change
        )
        self.width_value_label = self._add_scale_control(
            "Ketebalan Garis:",
            self.line_width,
            0.5,
            5.0,
            self.on_style_change,
            resolution=0.5
        )

    def setup_data_controls(self):
        tk.Frame(
            self.controls_container,
            height=2,
            bg="darkblue"
        ).pack(fill=tk.X, pady=16)

        tk.Label(
            self.controls_container,
            text="VISUALISASI DATA",
            font=("Arial", 14, "bold"),
            bg="lightblue"
        ).pack(pady=8)

        tk.Button(
            self.controls_container,
            text="Load Data CSV",
            font=("Arial", 11, "bold"),
            command=self.load_data,
            bg="orange",
            fg="white",
            width=20
        ).pack(pady=4)
        tk.Button(
            self.controls_container,
            text="Generate Sample Data",
            font=("Arial", 11),
            command=self.generate_sample_data,
            bg="green",
            fg="white",
            width=20
        ).pack(pady=4)

        self.data_info_label = tk.Label(
            self.controls_container,
            text="Belum ada data dimuat",
            font=("Arial", 9),
            bg="lightblue",
            wraplength=200
        )
        self.data_info_label.pack(pady=8)

        self.current_data = None
        self.plot_type = tk.StringVar(value="line")
        self._add_combo_control(
            "Jenis Plot:",
            self.plot_type,
            ["line", "scatter", "bar", "histogram", "box"],
            self.on_plot_type_change
        )

        self.use_subplot = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.controls_container,
            text="Gunakan Multiple Subplot",
            variable=self.use_subplot,
            command=self.toggle_subplot,
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=8)

        tk.Label(
            self.controls_container,
            text="Simulasi Real-time:",
            font=("Arial", 12, "bold"),
            bg="lightblue"
        ).pack(pady=(12, 3))

        self.realtime_active = tk.BooleanVar(value=False)
        self.realtime_btn = tk.Button(
            self.controls_container,
            text="Start Real-time",
            font=("Arial", 11),
            command=self.toggle_realtime,
            bg="red",
            fg="white",
            width=20
        )
        self.realtime_btn.pack(pady=4)

        tk.Label(
            self.controls_container,
            text="Kecepatan Update (ms):",
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=(8, 2))
        self.update_speed = tk.IntVar(value=500)
        tk.Scale(
            self.controls_container,
            from_=100,
            to=2000,
            resolution=100,
            orient=tk.HORIZONTAL,
            variable=self.update_speed,
            length=180,
            bg="lightblue"
        ).pack(pady=4)

        self.realtime_data = []
        self.max_points = 50
        self.realtime_after_id = None

    # ------------------------------------------------------------------
    # 4.3 Theme dan Style
    # ------------------------------------------------------------------
    def setup_theme_controls(self):
        # Theme section
        tk.Frame(
            self.controls_container,
            height=2,
            bg="darkblue"
        ).pack(fill=tk.X, pady=16)

        tk.Label(
            self.controls_container,
            text="TEMA & STYLE",
            font=("Arial", 14, "bold"),
            bg="lightblue"
        ).pack(pady=(4, 10))

        # Plot style
        tk.Label(
            self.controls_container,
            text="Plot Style:",
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=(5, 2))

        self.plot_style = tk.StringVar(value="default")
        style_combo = ttk.Combobox(
            self.controls_container,
            textvariable=self.plot_style,
            values=["default", "ggplot", "seaborn", "classic", "dark_background"],
            state="readonly",
            width=18
        )
        style_combo.pack(pady=5)
        style_combo.bind("<<ComboboxSelected>>", self.on_plot_style_change)

        # Color scheme
        tk.Label(
            self.controls_container,
            text="Color Scheme:",
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=(10, 2))

        self.color_scheme = tk.StringVar(value="default")
        color_combo = ttk.Combobox(
            self.controls_container,
            textvariable=self.color_scheme,
            values=["default", "viridis", "plasma", "inferno", "cool", "warm"],
            state="readonly",
            width=18
        )
        color_combo.pack(pady=5)
        color_combo.bind("<<ComboboxSelected>>", self.on_color_scheme_change)

        # Grid style
        self.show_grid = tk.BooleanVar(value=True)
        tk.Checkbutton(
            self.controls_container,
            text="Show Grid",
            variable=self.show_grid,
            command=self.update_grid,
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=5)

    def _refresh_plot(self):
        if self.current_data is not None:
            self.plot_data()
        else:
            self.update_plot()

    def on_plot_style_change(self, event=None):
        style = self.plot_style.get()
        style = self.STYLE_ALIASES.get(style, style)
        try:
            mstyle.use("default")  # reset dulu agar style tidak menumpuk
            mstyle.use(style)
        except (OSError, ValueError):
            messagebox.showerror("Error", f"Style '{style}' tidak tersedia")
            self.plot_style.set("default")
            mstyle.use("default")

        # Figure sudah dibuat sebelum style berubah, jadi warna dasarnya disetel ulang
        self.fig.set_facecolor(mpl.rcParams["figure.facecolor"])
        self._refresh_plot()

    def on_color_scheme_change(self, event=None):
        self._refresh_plot()

    def _apply_grid(self, ax):
        ax.grid(self.show_grid.get(), alpha=0.3)

    def update_grid(self):
        for ax in self.fig.axes:
            self._apply_grid(ax)
        self.canvas.draw()

    def get_colors(self, n_colors):
        scheme = self.color_scheme.get()
        default = [
            self.DEFAULT_COLORS[i % len(self.DEFAULT_COLORS)]
            for i in range(n_colors)
        ]
        if scheme == "default":
            return default
        try:
            cmap = colormaps[self.COLORMAP_ALIASES.get(scheme, scheme)]
            return [cmap(i / max(1, n_colors - 1)) for i in range(n_colors)]
        except KeyError:
            return default

    # ------------------------------------------------------------------
    # 4.2 Interactive Features dan Annotations
    # ------------------------------------------------------------------
    def setup_interactive_features(self):
        tk.Frame(
            self.controls_container,
            height=2,
            bg="darkblue"
        ).pack(fill=tk.X, pady=16)

        self.annotations = []
        self.click_cid = None
        self.interactive_mode = tk.BooleanVar(value=False)

        tk.Checkbutton(
            self.controls_container,
            text="Mode Interaktif (Click to Annotate)",
            variable=self.interactive_mode,
            command=self.toggle_interactive,
            font=("Arial", 10),
            bg="lightblue",
            wraplength=200
        ).pack(pady=10)

        tk.Button(
            self.controls_container,
            text="Clear Annotations",
            font=("Arial", 10),
            command=self.clear_annotations,
            bg="gray",
            fg="white",
            width=20
        ).pack(pady=5)

    def toggle_interactive(self):
        if self.interactive_mode.get():
            if self.click_cid is None:
                self.click_cid = self.canvas.mpl_connect(
                    "button_press_event", self.on_plot_click
                )
        elif self.click_cid is not None:
            self.canvas.mpl_disconnect(self.click_cid)
            self.click_cid = None

    def on_plot_click(self, event):
        if not self.interactive_mode.get() or event.inaxes != self.ax:
            return
        # Jangan menambah annotation saat tool zoom/pan di toolbar sedang aktif
        if self.toolbar.mode:
            return

        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return

        # Sumbu tanggal menghasilkan x berupa angka, ubah agar terbaca manusia
        if isinstance(self.ax.xaxis.get_major_formatter(), mdates.DateFormatter):
            x_text = mdates.num2date(x).strftime("%Y-%m-%d")
            annotation_text = f"({x_text}, {y:.2f})"
        else:
            annotation_text = f"({x:.2f}, {y:.2f})"

        annotation = self.ax.annotate(
            annotation_text,
            xy=(x, y),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0")
        )
        self.annotations.append(annotation)
        self.canvas.draw()

    def clear_annotations(self):
        # Hapus semua annotation teks yang masih menempel pada self.ax
        if hasattr(self, "ax") and hasattr(self.ax, "texts"):
            for ann in list(self.ax.texts):
                try:
                    ann.remove()
                except NotImplementedError:
                    ann.set_visible(False)
                except ValueError:
                    pass

        # Bersihkan juga referensi pada self.annotations
        for annotation in self.annotations:
            try:
                annotation.remove()
            except NotImplementedError:
                annotation.set_visible(False)
            except ValueError:
                pass

        self.annotations = []
        if hasattr(self, "canvas"):
            self.canvas.draw()

    # ------------------------------------------------------------------
    # 4.1 Export dan Save
    # ------------------------------------------------------------------
    def setup_export_controls(self):
        tk.Frame(
            self.controls_container,
            height=2,
            bg="darkblue"
        ).pack(fill=tk.X, pady=16)

        tk.Label(
            self.controls_container,
            text="EXPORT & SAVE",
            font=("Arial", 14, "bold"),
            bg="lightblue"
        ).pack(pady=10)

        tk.Button(
            self.controls_container,
            text="Save Plot",
            font=("Arial", 11, "bold"),
            command=self.save_plot,
            bg="purple",
            fg="white",
            width=20
        ).pack(pady=5)

        tk.Label(
            self.controls_container,
            text="Format:",
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=(10, 2))

        self.export_format = tk.StringVar(value="png")
        ttk.Combobox(
            self.controls_container,
            textvariable=self.export_format,
            values=["png", "jpg", "pdf", "svg", "eps"],
            state="readonly",
            width=18
        ).pack(pady=5)

        tk.Label(
            self.controls_container,
            text="Resolusi (DPI):",
            font=("Arial", 10),
            bg="lightblue"
        ).pack(pady=(10, 2))

        self.dpi_setting = tk.IntVar(value=300)
        tk.Scale(
            self.controls_container,
            from_=100,
            to=600,
            resolution=50,
            orient=tk.HORIZONTAL,
            variable=self.dpi_setting,
            length=180,
            bg="lightblue"
        ).pack(pady=5)

        # Praktikum 4.2: export data ke CSV
        tk.Button(
            self.controls_container,
            text="Export Data CSV",
            font=("Arial", 11),
            command=self.export_data_csv,
            bg="brown",
            fg="white",
            width=20
        ).pack(pady=(10, 20))

    def save_plot(self):
        format_ext = self.export_format.get()
        dpi = self.dpi_setting.get()

        file_path = filedialog.asksaveasfilename(
            title="Simpan Plot",
            defaultextension=f".{format_ext}",
            filetypes=[
                (f"{format_ext.upper()} files", f"*.{format_ext}"),
                ("All files", "*.*")
            ]
        )
        if not file_path:
            return

        try:
            self.fig.savefig(
                file_path,
                dpi=dpi,
                bbox_inches="tight",
                facecolor=self.fig.get_facecolor(),  # ikut tema (mis. dark_background)
                edgecolor="none"
            )
            self.update_status(f"Plot disimpan: {Path(file_path).name}")
            messagebox.showinfo(
                "Berhasil",
                f"Plot berhasil disimpan ke:\n{file_path}\nResolusi: {dpi} DPI"
            )
        except Exception as e:
            messagebox.showerror("Error", f"Gagal menyimpan plot:\n{str(e)}")

    def export_data_csv(self):
        if self.current_data is None:
            messagebox.showwarning("Peringatan", "Tidak ada data untuk diekspor!")
            return

        file_path = filedialog.asksaveasfilename(
            title="Export Data ke CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not file_path:
            return

        try:
            self.current_data.to_csv(file_path, index=False)
            self.update_status(f"Data diekspor: {Path(file_path).name}")
            messagebox.showinfo(
                "Berhasil",
                f"Data berhasil diekspor ke:\n{file_path}"
            )
        except Exception as e:
            messagebox.showerror("Error", f"Gagal mengekspor data:\n{str(e)}")

    # ------------------------------------------------------------------
    # 4.4 Status Bar dan Performance Info
    # ------------------------------------------------------------------
    def setup_status_bar(self):
        self.status_bar = tk.Frame(self.root, bg="gray", height=30)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_bar.pack_propagate(False)

        self.status_label = tk.Label(
            self.status_bar,
            text="Ready",
            bg="gray",
            fg="white",
            font=("Arial", 10)
        )
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)

        self.perf_label = tk.Label(
            self.status_bar,
            text="",
            bg="gray",
            fg="white",
            font=("Arial", 10)
        )
        self.perf_label.pack(side=tk.RIGHT, padx=10, pady=5)

    def update_status(self, message):
        self.status_label.config(text=message)
        self.root.update_idletasks()

    def update_performance_info(self, start_time):
        duration = (time.time() - start_time) * 1000  # ke milidetik
        self.perf_label.config(text=f"Render time: {duration:.1f}ms")

    # ------------------------------------------------------------------
    # 5.1 Menu Bar dan Keyboard Shortcuts
    # ------------------------------------------------------------------
    def create_menu_bar(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Data CSV", command=self.load_data, accelerator="Ctrl+O")
        file_menu.add_command(label="Generate Sample", command=self.generate_sample_data, accelerator="Ctrl+G")
        file_menu.add_separator()
        file_menu.add_command(label="Save Plot", command=self.save_plot, accelerator="Ctrl+S")
        file_menu.add_command(label="Export Data", command=self.export_data_csv, accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing, accelerator="Ctrl+Q")

        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_checkbutton(label="Show Grid", variable=self.show_grid, command=self.update_grid)
        view_menu.add_checkbutton(label="Interactive Mode", variable=self.interactive_mode, command=self.toggle_interactive)
        view_menu.add_checkbutton(label="Multiple Subplot", variable=self.use_subplot, command=self.toggle_subplot)
        view_menu.add_separator()
        view_menu.add_command(label="Clear Annotations", command=self.clear_annotations, accelerator="Esc")
        view_menu.add_command(label="Reset View", command=self.reset_view)
        view_menu.add_command(label="Refresh Plot", command=self.refresh_plot, accelerator="F5")

        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_checkbutton(
            label="Real-time Mode",
            variable=self.realtime_active,
            command=self.toggle_realtime_from_menu
        )
        tools_menu.add_separator()
        tools_menu.add_command(label="Statistics", command=self.show_statistics)
        tools_menu.add_command(label="Data Info", command=self.show_data_info)

        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Keyboard Shortcuts", command=self.show_shortcuts)
        help_menu.add_command(label="About", command=self.show_about)

    def toggle_realtime_from_menu(self):
        # Checkbutton di menu sudah membalik nilai realtime_active SEBELUM
        # command dipanggil, sedangkan toggle_realtime() membaca nilai lama.
        # Kembalikan dulu nilainya agar toggle_realtime() bekerja benar.
        self.realtime_active.set(not self.realtime_active.get())
        self.toggle_realtime()

    def setup_keyboard_shortcuts(self):
        shortcuts = {
            "o": self.load_data,
            "g": self.generate_sample_data,
            "s": self.save_plot,
            "e": self.export_data_csv,
            "q": self.on_closing,
        }
        for key, action in shortcuts.items():
            # Huruf kecil dan besar agar tetap jalan saat Caps Lock aktif
            self.root.bind(f"<Control-{key}>", lambda e, a=action: a())
            self.root.bind(f"<Control-{key.upper()}>", lambda e, a=action: a())

        self.root.bind("<F5>", lambda e: self.refresh_plot())
        self.root.bind("<Escape>", lambda e: self.clear_annotations())

    def reset_view(self):
        # Berlaku juga untuk mode multiple subplot
        for ax in self.fig.axes:
            ax.relim()
            ax.autoscale()
        self.canvas.draw()

    def refresh_plot(self):
        self._refresh_plot()

    def show_statistics(self):
        if self.current_data is None:
            messagebox.showwarning("Peringatan", "Tidak ada data untuk ditampilkan statistiknya!")
            return

        numeric_columns = self.current_data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) == 0:
            messagebox.showinfo("Info", "Tidak ada kolom numerik dalam data!")
            return

        # Create statistics window
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Statistik Data")
        stats_window.geometry("600x400")
        stats_window.configure(bg="white")

        # Text widget with scrollbar
        text_frame = tk.Frame(stats_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        stats_text = tk.Text(text_frame, wrap=tk.WORD, font=("Courier", 10))
        scrollbar = tk.Scrollbar(text_frame)

        stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        stats_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=stats_text.yview)

        # Generate statistics
        stats_info = "STATISTIK DATA\n" + "=" * 50 + "\n\n"
        stats_info += f"Jumlah baris: {len(self.current_data)}\n"
        stats_info += f"Jumlah kolom: {len(self.current_data.columns)}\n\n"

        for col in numeric_columns:
            stats_info += f"KOLOM: {col}\n" + "-" * 30 + "\n"
            data_col = self.current_data[col].dropna()
            stats_info += f"Count: {len(data_col)}\n"
            stats_info += f"Mean: {data_col.mean():.4f}\n"
            stats_info += f"Std: {data_col.std():.4f}\n"
            stats_info += f"Min: {data_col.min():.4f}\n"
            stats_info += f"25%: {data_col.quantile(0.25):.4f}\n"
            stats_info += f"50%: {data_col.median():.4f}\n"
            stats_info += f"75%: {data_col.quantile(0.75):.4f}\n"
            stats_info += f"Max: {data_col.max():.4f}\n\n"

        stats_text.insert(tk.END, stats_info)
        stats_text.config(state=tk.DISABLED)

    def show_data_info(self):
        if self.current_data is None:
            messagebox.showwarning("Peringatan", "Tidak ada data yang dimuat!")
            return

        rows, cols = self.current_data.shape
        numeric_cols = len(self.current_data.select_dtypes(include=[np.number]).columns)
        text_cols = len(self.current_data.select_dtypes(include=["object"]).columns)

        info = f"""INFORMASI DATA:

Dimensi: {rows} baris × {cols} kolom
Kolom numerik: {numeric_cols}
Kolom teks: {text_cols}

KOLOM YANG TERSEDIA:
{', '.join(str(c) for c in self.current_data.columns)}

SAMPLE DATA (5 baris pertama):
{self.current_data.head().to_string()}"""

        messagebox.showinfo("Informasi Data", info)

    def show_shortcuts(self):
        shortcuts = """KEYBOARD SHORTCUTS:

Ctrl+O - Load Data CSV
Ctrl+G - Generate Sample Data
Ctrl+S - Save Plot
Ctrl+E - Export Data CSV
Ctrl+Q - Exit Application
F5 - Refresh Plot
Esc - Clear Annotations

MOUSE INTERACTION:
- Click pada plot (saat Interactive Mode aktif) untuk menambah annotation
- Gunakan toolbar untuk zoom, pan, dan navigasi plot"""

        messagebox.showinfo("Keyboard Shortcuts", shortcuts)

    def show_about(self):
        about_text = """DATA VISUALIZER v1.0

Aplikasi visualisasi data interaktif yang dibuat dengan:
- Python 3.x
- Tkinter (GUI Framework)
- Matplotlib (Plotting Library)
- NumPy & Pandas (Data Processing)

Fitur Utama:
✓ Visualisasi fungsi matematika real-time
✓ Import dan visualisasi data CSV
✓ Multiple plot types (line, scatter, bar, histogram, box)
✓ Real-time data simulation
✓ Interactive annotations
✓ Export plot dalam berbagai format
✓ Multiple themes dan color schemes

Developed for educational purposes."""

        messagebox.showinfo("About Data Visualizer", about_text)

    def on_closing(self):
        if messagebox.askokcancel("Exit", "Apakah Anda yakin ingin keluar?"):
            # Hentikan real-time (dan batalkan jadwal after) sebelum menutup
            self._stop_realtime()
            self.root.destroy()

    # ------------------------------------------------------------------
    # 5.2 Error Handling dan User Experience Improvements
    # ------------------------------------------------------------------
    def safe_execute(self, func, error_message="An error occurred"):
        """Wrapper untuk menjalankan fungsi dengan error handling yang baik"""
        try:
            return func()
        except Exception as e:
            error_details = f"{error_message}\n\nTechnical details:\n{str(e)}"
            messagebox.showerror("Error", error_details)
            self.update_status(f"Error: {error_message}")
            return None

    def validate_data_requirements(self, min_numeric_cols=1):
        """Validasi apakah data memenuhi requirements minimum"""
        if self.current_data is None:
            messagebox.showwarning("Data Required", "Please load or generate data first!")
            self.update_status("Data required")
            return False

        numeric_columns = self.current_data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) < min_numeric_cols:
            messagebox.showwarning(
                "Insufficient Data",
                f"At least {min_numeric_cols} numeric column(s) required!"
            )
            self.update_status("Insufficient data")
            return False

        return True

    # ------------------------------------------------------------------
    # Helper kontrol
    # ------------------------------------------------------------------
    def _add_scale_control(
        self,
        label_text,
        variable,
        minimum,
        maximum,
        callback,
        resolution=0.1
    ):
        tk.Label(
            self.controls_container,
            text=label_text,
            font=("Arial", 12, "bold"),
            bg="lightblue"
        ).pack(pady=(12, 3))

        tk.Scale(
            self.controls_container,
            from_=minimum,
            to=maximum,
            resolution=resolution,
            orient=tk.HORIZONTAL,
            variable=variable,
            command=callback,
            length=200,
            bg="lightblue"
        ).pack(pady=3)

        value_label = tk.Label(
            self.controls_container,
            text=f"Nilai: {variable.get():.2f}",
            font=("Arial", 10),
            bg="lightblue"
        )
        value_label.pack()
        return value_label

    def _add_combo_control(self, label_text, variable, values, callback):
        tk.Label(
            self.controls_container,
            text=label_text,
            font=("Arial", 12, "bold"),
            bg="lightblue"
        ).pack(pady=(12, 3))

        combo = ttk.Combobox(
            self.controls_container,
            textvariable=variable,
            values=values,
            state="readonly",
            width=18
        )
        combo.pack(pady=3)
        combo.bind("<<ComboboxSelected>>", callback)
        return combo

    def setup_plot(self):
        # Membuat Figure matplotlib
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)

        # Embed plot ke dalam Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Toolbar navigasi
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()

        # Plot awal
        self.update_plot()

    def update_plot(self):
        if self.realtime_active.get():
            return

        start_time = time.time()
        self.update_status("Plotting data...")

        self.fig.clear()
        self.annotations = []
        self.ax = self.fig.add_subplot(111)

        # Hitung data berdasarkan parameter dan fungsi yang dipilih
        x = np.linspace(0, 10, 100)
        frequency = self.frequency.get()
        amplitude = self.amplitude.get()
        phase = self.phase.get()
        function_type = self.function_type.get()

        if function_type == "sin":
            y = amplitude * np.sin(frequency * x + phase)
            title = f"y = {amplitude:.1f} * sin({frequency:.1f}x + {phase:.2f})"
        elif function_type == "cos":
            y = amplitude * np.cos(frequency * x + phase)
            title = f"y = {amplitude:.1f} * cos({frequency:.1f}x + {phase:.2f})"
        elif function_type == "tan":
            y = np.clip(amplitude * np.tan(frequency * x + phase), -10, 10)
            title = f"y = {amplitude:.1f} * tan({frequency:.1f}x + {phase:.2f})"
        elif function_type == "exp":
            y = amplitude * np.exp(frequency * (x - 5) + phase)
            y = np.clip(y, 0, 100)
            title = f"y = {amplitude:.1f} * exp({frequency:.1f}(x - 5) + {phase:.2f})"
        else:
            y = amplitude * np.log(frequency * x + 1) + phase
            title = f"y = {amplitude:.1f} * log({frequency:.1f}x + 1) + {phase:.2f}"

        line_style = self.line_style.get()
        plot_options = {"linestyle": line_style}
        if line_style in ("o-", "s-", "^-"):
            plot_options.update(linestyle="-", marker=line_style[0])

        self.ax.plot(
            x,
            y,
            color=self.line_color.get(),
            linewidth=self.line_width.get(),
            **plot_options
        )
        self.ax.set_title(title, fontsize=14)
        self.ax.set_xlabel("X", fontsize=12)
        self.ax.set_ylabel("Y", fontsize=12)
        self._apply_grid(self.ax)

        # Refresh canvas
        self.canvas.draw()
        self.update_performance_info(start_time)
        self.update_status("Plot ready")

    def load_data(self):
        file_path = filedialog.askopenfilename(
            title="Pilih file CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not file_path:
            return

        self.update_status("Loading data...")
        try:
            data = pd.read_csv(file_path)
        except (
            OSError,
            UnicodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError
        ) as error:
            self.update_status("Gagal memuat data")
            messagebox.showerror("Error", f"Gagal membaca file:\n{error}")
            return

        if data.empty:
            self.update_status("File CSV kosong")
            messagebox.showwarning("Peringatan", "File CSV tidak berisi data.")
            return

        for column in data.select_dtypes(include=["object"]).columns:
            column_name = str(column).lower()
            if any(hint in column_name for hint in ("date", "time", "tanggal", "waktu")):
                parsed_dates = pd.to_datetime(data[column], errors="coerce")
                non_empty = data[column].notna()
                if non_empty.any() and parsed_dates[non_empty].notna().all():
                    data[column] = parsed_dates

        self._stop_realtime()
        self.current_data = data
        self.data_info_label.config(
            text=(
                f"Data dimuat:\n{len(data)} baris, {len(data.columns)} kolom\n"
                f"File: {Path(file_path).name}"
            )
        )
        self.update_status(f"Data loaded: {len(data)} rows")
        # plot_data() menimpa status menjadi "Plot ready"; tampilkan info data lagi
        if self.plot_data():
            self.update_status(f"Data loaded: {len(data)} rows - Plot ready")

    def generate_sample_data(self):
        self._stop_realtime()
        self.update_status("Generating sample data...")

        dates = pd.date_range(start="2023-01-01", end="2023-12-31", freq="D")
        day_index = np.arange(len(dates))
        trend = np.linspace(100, 200, len(dates))
        seasonal = 30 * np.sin(2 * np.pi * day_index / 365.25)
        sales = trend + seasonal + np.random.normal(0, 15, len(dates))

        temperature = (
            25
            + 10 * np.sin(2 * np.pi * day_index / 365.25)
            + np.random.normal(0, 5, len(dates))
        )
        self.current_data = pd.DataFrame({
            "Date": dates,
            "Sales": sales,
            "Temperature": temperature,
            "Category_A": sales * 0.6 + np.random.normal(0, 10, len(dates)),
            "Category_B": sales * 0.4 + np.random.normal(0, 8, len(dates))
        })

        self.data_info_label.config(
            text=(
                f"Sample data dibuat:\n{len(self.current_data)} baris, "
                f"{len(self.current_data.columns)} kolom\nData penjualan tahunan"
            )
        )
        if self.plot_data():
            self.update_status(
                f"Sample data: {len(self.current_data)} rows - Plot ready"
            )

    def plot_data(self):
        if self.current_data is None or self.realtime_active.get():
            return

        start_time = time.time()
        self.update_status("Plotting data...")

        if self.use_subplot.get():
            success = self.safe_execute(self.setup_subplot, "Failed to create subplots")
        else:
            success = self.setup_single_plot()

        # Jika gagal, biarkan status error/peringatan tetap terlihat
        if success:
            self.update_performance_info(start_time)
            self.update_status("Plot ready")
        return bool(success)

    def plot_data_advanced(self):
        # 5.2: validasi data dulu, lalu plot dengan error handling
        if not self.validate_data_requirements():
            return False
        return self.safe_execute(self._plot_data_advanced, "Failed to plot data")

    def _plot_data_advanced(self):
        self.ax.clear()
        self.annotations = []
        numeric_columns = self.current_data.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        date_columns = [
            column
            for column in self.current_data.columns
            if pd.api.types.is_datetime64_any_dtype(self.current_data[column])
        ]
        plot_type = self.plot_type.get()

        if not numeric_columns:
            self.ax.text(
                0.5,
                0.5,
                "Data tidak memiliki kolom numerik untuk diplot.",
                ha="center",
                va="center",
                transform=self.ax.transAxes
            )
        elif plot_type == "line":
            if date_columns:
                date_column = date_columns[0]
                plotted_columns = numeric_columns[:5]
                colors = self.get_colors(len(plotted_columns))
                for index, column in enumerate(plotted_columns):
                    self.ax.plot(
                        self.current_data[date_column],
                        self.current_data[column],
                        color=colors[index],
                        label=str(column),
                        linewidth=2,
                        marker="o" if len(self.current_data) < 50 else None,
                        markersize=3
                    )
                self.ax.set_xlabel("Tanggal")
                self.ax.set_ylabel("Nilai")
                self.ax.legend()
                self.ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                self.ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                self.fig.autofmt_xdate()
            else:
                column = numeric_columns[0]
                self.ax.plot(
                    self.current_data[column],
                    color=self.get_colors(1)[0],
                    linewidth=2
                )
                self.ax.set_xlabel("Index")
                self.ax.set_ylabel(str(column))
        elif plot_type == "scatter":
            if len(numeric_columns) >= 2:
                x_column, y_column = numeric_columns[:2]
                points = self.current_data[[x_column, y_column]].dropna()
                self.ax.scatter(
                    points[x_column],
                    points[y_column],
                    alpha=0.6,
                    s=50,
                    color=self.get_colors(1)[0]
                )
                self.ax.set_xlabel(str(x_column))
                self.ax.set_ylabel(str(y_column))
            else:
                self._show_plot_message("Scatter plot memerlukan 2 kolom numerik.")
        elif plot_type == "bar":
            column = numeric_columns[0]
            values = self.current_data[column].head(20)
            self.ax.bar(range(len(values)), values, color=self.get_colors(1)[0])
            self.ax.set_xlabel("Index")
            self.ax.set_ylabel(str(column))
        elif plot_type == "histogram":
            column = numeric_columns[0]
            values = self.current_data[column].dropna()
            if not values.empty:
                self.ax.hist(
                    values,
                    bins=30,
                    alpha=0.7,
                    color=self.get_colors(1)[0],
                    edgecolor="black"
                )
            self.ax.set_xlabel(str(column))
            self.ax.set_ylabel("Frekuensi")
        elif plot_type == "box":
            columns = [
                column for column in numeric_columns[:5]
                if self.current_data[column].notna().any()
            ]
            if columns:
                box_plot = self.ax.boxplot(
                    [self.current_data[column].dropna() for column in columns],
                    patch_artist=True
                )
                for patch, color in zip(box_plot["boxes"], self.get_colors(len(columns))):
                    patch.set_facecolor(color)
                self.ax.set_xticks(range(1, len(columns) + 1), [str(c) for c in columns])
                self.ax.set_ylabel("Nilai")
                self.fig.autofmt_xdate()
            else:
                self._show_plot_message("Tidak ada nilai untuk ditampilkan.")

        self.ax.set_title(f"{plot_type.title()} Plot")
        self._apply_grid(self.ax)
        self.fig.tight_layout()
        self.canvas.draw()
        return True

    def _show_plot_message(self, text):
        self.ax.text(
            0.5,
            0.5,
            text,
            ha="center",
            va="center",
            transform=self.ax.transAxes
        )

    def toggle_subplot(self):
        if self.current_data is None:
            messagebox.showwarning("Peringatan", "Muat data terlebih dahulu!")
            self.use_subplot.set(False)
            return
        self.plot_data()

    def setup_single_plot(self):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        return self.plot_data_advanced()

    def setup_subplot(self):
        numeric_columns = self.current_data.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        if len(numeric_columns) < 2:
            messagebox.showinfo(
                "Info",
                "Minimal 2 kolom numerik diperlukan untuk subplot."
            )
            self.use_subplot.set(False)
            return self.setup_single_plot()

        n_plots = min(len(numeric_columns), 6)
        rows, columns = (1, 2) if n_plots == 2 else (2, 2) if n_plots <= 4 else (2, 3)
        self.fig.clear()
        self.annotations = []
        # Satu warna dari color scheme untuk tiap subplot
        colors = self.get_colors(n_plots)

        for index, column in enumerate(numeric_columns[:n_plots]):
            ax = self.fig.add_subplot(rows, columns, index + 1)
            values = self.current_data[column].dropna()
            color = colors[index]
            if index == 0:
                ax.plot(values, color=color, linewidth=1.5)
                ax.set_title(f"Line: {column}")
            elif index == 1:
                if not values.empty:
                    ax.hist(values, bins=20, alpha=0.7, color=color, edgecolor="black")
                ax.set_title(f"Histogram: {column}")
            elif index == 2:
                if not values.empty:
                    box_plot = ax.boxplot(values, patch_artist=True)
                    for patch in box_plot["boxes"]:
                        patch.set_facecolor(color)
                ax.set_title(f"Box: {column}")
            else:
                points = self.current_data[[numeric_columns[0], column]].dropna()
                ax.scatter(
                    points[numeric_columns[0]],
                    points[column],
                    alpha=0.6,
                    color=color
                )
                ax.set_title(f"Scatter: {column}")
            self._apply_grid(ax)
            if index == 0:
                self.ax = ax

        self.fig.tight_layout()
        self.canvas.draw()
        return True

    def on_plot_type_change(self, event=None):
        if self.current_data is None:
            messagebox.showwarning("Peringatan", "Muat data terlebih dahulu!")
            return
        self.plot_data()

    def toggle_realtime(self):
        if self.realtime_active.get():
            self._stop_realtime()
            self.plot_data() if self.current_data is not None else self.update_plot()
            return

        self.realtime_data.clear()
        self.realtime_active.set(True)
        self.realtime_btn.config(text="Stop Real-time", bg="green")
        self.update_status("Real-time running...")
        self._schedule_realtime_update()

    def _schedule_realtime_update(self):
        self.realtime_after_id = self.root.after(
            self.update_speed.get(),
            self._update_realtime_data
        )

    def _update_realtime_data(self):
        self.realtime_after_id = None
        if not self.realtime_active.get():
            return

        timestamp = (
            self.realtime_data[-1]["timestamp"] + 1
            if self.realtime_data
            else 0
        )
        self.realtime_data.append({
            "timestamp": timestamp,
            "sensor1": 50 + 20 * np.sin(timestamp * 0.1) + np.random.normal(0, 5),
            "sensor2": 30 + 15 * np.cos(timestamp * 0.15) + np.random.normal(0, 3),
            "sensor3": 40 + 10 * np.sin(timestamp * 0.08) + np.random.normal(0, 4)
        })
        if len(self.realtime_data) > self.max_points:
            self.realtime_data.pop(0)

        self.update_realtime_plot()
        if self.realtime_active.get():
            self._schedule_realtime_update()

    def update_realtime_plot(self):
        if not self.realtime_data:
            return

        start_time = time.time()
        self.fig.clear()
        self.annotations = []
        self.ax = self.fig.add_subplot(111)
        timestamps = [point["timestamp"] for point in self.realtime_data]
        for sensor, color, label in (
            ("sensor1", "blue", "Sensor 1"),
            ("sensor2", "red", "Sensor 2"),
            ("sensor3", "green", "Sensor 3")
        ):
            self.ax.plot(
                timestamps,
                [point[sensor] for point in self.realtime_data],
                color=color,
                label=label,
                linewidth=2
            )

        self.ax.set_title("Real-time Sensor Data")
        self.ax.set_xlabel("Waktu")
        self.ax.set_ylabel("Nilai")
        self.ax.legend()
        self._apply_grid(self.ax)
        if len(timestamps) > 10:
            self.ax.set_xlim(timestamps[0], timestamps[-1])
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.update_performance_info(start_time)

    def _stop_realtime(self):
        self.realtime_active.set(False)
        if self.realtime_after_id is not None:
            self.root.after_cancel(self.realtime_after_id)
            self.realtime_after_id = None
        self.realtime_btn.config(text="Start Real-time", bg="red")

    def on_parameter_change(self, value=None):
        self.freq_value_label.config(text=f"Nilai: {self.frequency.get():.2f}")
        self.amp_value_label.config(text=f"Nilai: {self.amplitude.get():.2f}")
        self.phase_value_label.config(text=f"Nilai: {self.phase.get():.2f}")
        self.update_plot()

    def on_function_change(self, event=None):
        self.update_plot()

    def on_style_change(self, value=None):
        self.width_value_label.config(text=f"Nilai: {self.line_width.get():.2f}")
        self.update_plot()

# Membuat dan menjalankan aplikasi
if __name__ == "__main__":
    root = tk.Tk()
    app = DataVisualizer(root)
    root.mainloop()
