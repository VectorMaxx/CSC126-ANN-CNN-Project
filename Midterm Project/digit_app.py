import os
import cv2
import numpy as np
import tkinter as tk

from PIL import Image, ImageDraw, ImageOps
from tensorflow.keras.models import load_model

ANN_MODEL_PATH = "saved_models/ann_model.h5"
CNN_MODEL_PATH = "saved_models/cnn_model.h5"

CANVAS_WIDTH = 280
CANVAS_HEIGHT = 280
BRUSH_SIZE = 14
BG_COLOR = "white"
DRAW_COLOR = "black"

ANN_CONFIDENCE_THRESHOLD = 70.0
CNN_CONFIDENCE_THRESHOLD = 70.0
MIN_PIXEL_THRESHOLD = 50

if not os.path.exists(ANN_MODEL_PATH):
    raise FileNotFoundError(f"ANN model not found: {ANN_MODEL_PATH}")

if not os.path.exists(CNN_MODEL_PATH):
    raise FileNotFoundError(f"CNN model not found: {CNN_MODEL_PATH}")

ann_model = load_model(ANN_MODEL_PATH)
cnn_model = load_model(CNN_MODEL_PATH)


def preprocess_pil_image_for_models(pil_img):
    img = pil_img.convert("L")
    img = ImageOps.invert(img)

    img_np = np.array(img)
    nonzero_pixels = np.count_nonzero(img_np > 20)

    img_np = cv2.GaussianBlur(img_np, (5, 5), 0)
    _, thresh = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        padded = np.zeros((28, 28), dtype=np.float32)
        return padded.reshape(1, 784), padded.reshape(1, 28, 28, 1), nonzero_pixels, False

    x, y, w, h = cv2.boundingRect(coords)
    digit = thresh[y:y + h, x:x + w]

    if w > h:
        new_w = 20
        new_h = max(1, int(round(h * (20 / w))))
    else:
        new_h = 20
        new_w = max(1, int(round(w * (20 / h))))

    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    box20 = np.zeros((20, 20), dtype=np.uint8)
    xoff = (20 - new_w) // 2
    yoff = (20 - new_h) // 2
    box20[yoff:yoff + new_h, xoff:xoff + new_w] = digit

    padded = np.zeros((28, 28), dtype=np.uint8)
    padded[4:24, 4:24] = box20
    padded = padded.astype("float32") / 255.0

    ann_input = padded.reshape(1, 784)
    cnn_input = padded.reshape(1, 28, 28, 1)

    return ann_input, cnn_input, nonzero_pixels, True


class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSC126 - Midterm Project")
        self.root.geometry("1180x560")
        self.root.configure(bg="#edf2f7")
        self.root.resizable(False, False)

        self.display_width = 3
        self.display_height = 2
        self.normal_display_font = ("Arial", 80, "bold")
        self.unknown_display_font = ("Arial", 80, "bold")

        header_frame = tk.Frame(root, bg="#edf2f7")
        header_frame.pack(fill="x", pady=(15, 5), padx=20)

        name_frame = tk.Frame(header_frame, bg="#edf2f7")
        name_frame.pack(side="left", anchor="nw")

        tk.Label(
            name_frame,
            text="Russel T. Pilan",
            font=("Arial", 13, "bold"),
            bg="#edf2f7",
            fg="#1f2937"
        ).pack(anchor="w")

        tk.Label(
            name_frame,
            text="Jherzell Jane P. Sayahan",
            font=("Arial", 13, "bold"),
            bg="#edf2f7",
            fg="#1f2937"
        ).pack(anchor="w")

        title_frame = tk.Frame(header_frame, bg="#edf2f7")
        title_frame.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(
            title_frame,
            text="CSC126 - Midterm Project",
            font=("Arial", 20, "bold"),
            bg="#edf2f7",
            fg="#111827"
        ).pack()

        tk.Label(
            title_frame,
            text="Handwritten Digit Recognition using ANN and CNN",
            font=("Arial", 11),
            bg="#edf2f7",
            fg="#4b5563"
        ).pack()

        main_frame = tk.Frame(root, bg="#edf2f7")
        main_frame.pack(pady=20)

        ann_outer = tk.Frame(main_frame, bg="#dbeafe", bd=3, relief="ridge")
        ann_outer.grid(row=0, column=0, padx=18, ipadx=15, ipady=15)

        tk.Label(
            ann_outer,
            text="ANN MODEL",
            font=("Arial", 16, "bold"),
            bg="#dbeafe",
            fg="#1d4ed8"
        ).pack(pady=(5, 15))

        self.ann_display = tk.Label(
            ann_outer,
            text="-",
            font=self.normal_display_font,
            width=self.display_width,
            height=self.display_height,
            bg="white",
            fg="#1e3a8a",
            bd=3,
            relief="solid",
            anchor="center",
            justify="center"
        )
        self.ann_display.pack(padx=20, pady=10)

        self.ann_pred_label = tk.Label(
            ann_outer,
            text="Predicted Number: -",
            font=("Arial", 13, "bold"),
            bg="#dbeafe",
            fg="#1e3a8a"
        )
        self.ann_pred_label.pack(pady=(15, 6))

        self.ann_conf_label = tk.Label(
            ann_outer,
            text="Confidence: -",
            font=("Arial", 12),
            bg="#dbeafe",
            fg="#1e40af"
        )
        self.ann_conf_label.pack(pady=(0, 8))

        center_outer = tk.Frame(main_frame, bg="#f8fafc", bd=3, relief="ridge")
        center_outer.grid(row=0, column=1, padx=18, ipadx=15, ipady=15)

        tk.Label(
            center_outer,
            text="DRAW HERE",
            font=("Arial", 16, "bold"),
            bg="#f8fafc",
            fg="#111827"
        ).pack(pady=(5, 15))

        self.canvas = tk.Canvas(
            center_outer,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg=BG_COLOR,
            bd=3,
            relief="solid",
            highlightthickness=1,
            highlightbackground="#9ca3af"
        )
        self.canvas.pack(padx=20, pady=10)

        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.draw)

        self.image = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "white")
        self.draw_obj = ImageDraw.Draw(self.image)

        btn_frame = tk.Frame(center_outer, bg="#f8fafc")
        btn_frame.pack(pady=(18, 10))

        self.predict_center_btn = tk.Button(
            btn_frame,
            text="Predict",
            font=("Arial", 13, "bold"),
            bg="#2563eb",
            fg="white",
            width=12,
            height=2,
            command=self.predict_digit,
            cursor="hand2"
        )
        self.predict_center_btn.grid(row=0, column=0, padx=8)

        self.clear_center_btn = tk.Button(
            btn_frame,
            text="Clear",
            font=("Arial", 13, "bold"),
            bg="#dc2626",
            fg="white",
            width=12,
            height=2,
            command=self.clear_canvas,
            cursor="hand2"
        )
        self.clear_center_btn.grid(row=0, column=1, padx=8)

        cnn_outer = tk.Frame(main_frame, bg="#dcfce7", bd=3, relief="ridge")
        cnn_outer.grid(row=0, column=2, padx=18, ipadx=15, ipady=15)

        tk.Label(
            cnn_outer,
            text="CNN MODEL",
            font=("Arial", 16, "bold"),
            bg="#dcfce7",
            fg="#059669"
        ).pack(pady=(5, 15))

        self.cnn_display = tk.Label(
            cnn_outer,
            text="-",
            font=self.normal_display_font,
            width=self.display_width,
            height=self.display_height,
            bg="white",
            fg="#065f46",
            bd=3,
            relief="solid",
            anchor="center",
            justify="center"
        )
        self.cnn_display.pack(padx=20, pady=10)

        self.cnn_pred_label = tk.Label(
            cnn_outer,
            text="Predicted Number: -",
            font=("Arial", 13, "bold"),
            bg="#dcfce7",
            fg="#065f46"
        )
        self.cnn_pred_label.pack(pady=(15, 6))

        self.cnn_conf_label = tk.Label(
            cnn_outer,
            text="Confidence: -",
            font=("Arial", 12),
            bg="#dcfce7",
            fg="#047857"
        )
        self.cnn_conf_label.pack(pady=(0, 8))

        self.status_label = tk.Label(
            root,
            text="Draw a digit, then click Predict.",
            font=("Arial", 11, "italic"),
            bg="#edf2f7",
            fg="#374151"
        )
        self.status_label.pack(pady=(0, 8))

        bottom_frame = tk.Frame(root, bg="#edf2f7")
        bottom_frame.pack(pady=5)

        save_btn = tk.Button(
            bottom_frame,
            text="Save Input",
            font=("Arial", 13, "bold"),
            bg="#7c3aed",
            fg="white",
            width=14,
            height=2,
            command=self.save_input_image,
            cursor="hand2"
        )
        save_btn.pack()

    def draw(self, event):
        x1 = event.x - BRUSH_SIZE
        y1 = event.y - BRUSH_SIZE
        x2 = event.x + BRUSH_SIZE
        y2 = event.y + BRUSH_SIZE

        self.canvas.create_oval(x1, y1, x2, y2, fill=DRAW_COLOR, outline=DRAW_COLOR)
        self.draw_obj.ellipse([x1, y1, x2, y2], fill=DRAW_COLOR, outline=DRAW_COLOR)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "white")
        self.draw_obj = ImageDraw.Draw(self.image)

        self.ann_display.config(
            text="-",
            font=self.normal_display_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.ann_pred_label.config(text="Predicted Number: -")
        self.ann_conf_label.config(text="Confidence: -")

        self.cnn_display.config(
            text="-",
            font=self.normal_display_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.cnn_pred_label.config(text="Predicted Number: -")
        self.cnn_conf_label.config(text="Confidence: -")

        self.status_label.config(text="Draw a digit, then click Predict.", fg="#374151")

    def set_unknown_output(self, ann_conf, cnn_conf, message):
        self.ann_display.config(
            text="?",
            font=self.unknown_display_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.ann_pred_label.config(text="Predicted Number: Unknown")
        self.ann_conf_label.config(text=f"Confidence: {ann_conf:.2f}%")

        self.cnn_display.config(
            text="?",
            font=self.unknown_display_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.cnn_pred_label.config(text="Predicted Number: Unknown")
        self.cnn_conf_label.config(text=f"Confidence: {cnn_conf:.2f}%")

        self.status_label.config(text=message, fg="#b91c1c")

    def predict_digit(self):
        ann_input, cnn_input, nonzero_pixels, has_content = preprocess_pil_image_for_models(self.image)

        if not has_content or nonzero_pixels < MIN_PIXEL_THRESHOLD:
            self.set_unknown_output(0.0, 0.0, "No valid digit detected. Please draw a number.")
            return

        ann_probs = ann_model.predict(ann_input, verbose=0)[0]
        cnn_probs = cnn_model.predict(cnn_input, verbose=0)[0]

        ann_digit = int(np.argmax(ann_probs))
        cnn_digit = int(np.argmax(cnn_probs))

        ann_conf = float(np.max(ann_probs) * 100)
        cnn_conf = float(np.max(cnn_probs) * 100)

        ann_unknown = ann_conf < ANN_CONFIDENCE_THRESHOLD
        cnn_unknown = cnn_conf < CNN_CONFIDENCE_THRESHOLD

        if ann_unknown and cnn_unknown:
            self.set_unknown_output(ann_conf, cnn_conf, "Input is unclear or not a valid digit.")
            return

        ann_output = "Unknown" if ann_unknown else str(ann_digit)
        cnn_output = "Unknown" if cnn_unknown else str(cnn_digit)

        ann_display_text = "?" if ann_unknown else ann_output
        cnn_display_text = "?" if cnn_unknown else cnn_output

        ann_font = self.unknown_display_font if ann_unknown else self.normal_display_font
        cnn_font = self.unknown_display_font if cnn_unknown else self.normal_display_font

        self.ann_display.config(
            text=ann_display_text,
            font=ann_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.ann_pred_label.config(text=f"Predicted Number: {ann_output}")
        self.ann_conf_label.config(text=f"Confidence: {ann_conf:.2f}%")

        self.cnn_display.config(
            text=cnn_display_text,
            font=cnn_font,
            width=self.display_width,
            height=self.display_height,
            anchor="center",
            justify="center"
        )
        self.cnn_pred_label.config(text=f"Predicted Number: {cnn_output}")
        self.cnn_conf_label.config(text=f"Confidence: {cnn_conf:.2f}%")

        if ann_unknown or cnn_unknown:
            self.status_label.config(text="Low confidence detected. One model marked the input as Unknown.", fg="#b45309")
        else:
            self.status_label.config(text="Prediction completed successfully.", fg="#166534")

    def save_input_image(self):
        os.makedirs("results", exist_ok=True)
        self.image.save("results/last_drawn_digit.png")
        print("Saved: results/last_drawn_digit.png")


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()