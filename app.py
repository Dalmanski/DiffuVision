import os, sys, json, time, threading
from pathlib import Path
from tkinter import filedialog
import customtkinter as ctk
from PIL import Image, ImageEnhance, ImageFilter, ImageTk, ImageOps
import numpy as np, torch
import torchvision.transforms.functional as TF
sys.modules.setdefault('torchvision.transforms.functional_tensor', TF)
from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler, ControlNetModel, StableDiffusionControlNetInpaintPipeline
import modules.img_classify as img_classify
from modules.upscale_img import enhance
from modules.segment_img import SegmentImageMixin
from widgets.json_textbox import JSONTextBox
from widgets.console_textbox import ConsoleTextBox
from widgets.ctk_theme import ConfigCTkTheme
from widgets.crop_img import CropImageMixin
from widgets.ctk_utils import CanvasCTk, GradientBtn
from widgets.gif_anim import GifAnimationMixin
from utils.config_manager import ConfigManager
from utils.access_gate import open_payload
from utils.image_loader import load_image, flatten_alpha, pixel_box
from utils.model_utils import clear_gpu
from modules.sd_ideal import SDIdealImageMixin
from modules.save_output import SaveOutputMixin, SAVE_MODES
from utils import chain_bridge

BASE_DIR = Path(__file__).resolve().parent
ConfigManager.load_env(BASE_DIR)
ConfigCTkTheme()
MODEL_DIR = BASE_DIR / 'model'
DEFAULT_JSON = BASE_DIR / 'config/sd/default.json'
CHILI_BIN = BASE_DIR / 'config/sd/chili.bin'
CONTROLNET_OPENPOSE = 'lllyasviel/control_v11p_sd15_openpose'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_OPTIONS = {}
DEFAULT_MODEL = ''
RATIO_OPTIONS = ['FREE', '1:1', '4:3', '3:2', '16:9', '5:4', '4:5', '3:4', '2:3', '9:16']
LOADING_GIF = 'images\\gif\\loading.gif'

class GenerationStopped(Exception):
    pass

class App(GifAnimationMixin, SegmentImageMixin, CropImageMixin, SDIdealImageMixin, SaveOutputMixin, ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title('DiffuVision - Inpainting with Stable Diffusion')
        self.iconbitmap('favicon.ico')
        self.geometry('1600x1150')
        self.minsize(1100, 900)
        self.pipe = None
        self.model_name = None
        self.dtype = None
        self.segmentation = None
        self.manual_mode = False
        self.brush_mode = False
        self.stroke = None
        self.undo_stack = []
        self.redo_stack = []
        self.brush_size = ctk.IntVar(value=20)
        self.manual_loading = False
        self.manual_segmenter = None
        self.manual_image = None
        self.manual_base_mask = None
        self.original_image = None
        self.raw_image = None
        self.enhanced_image = None
        self.enhance_loading = False
        self.input_image = None
        self.sd_input_image = None
        self.output_image = None
        self.input_path = None
        self.img_name = None
        self.last_dir = None
        self.gen_count = 0
        self.mask_image = None
        self.mask_src = None
        self.class_loading = False
        self.processing = False
        self.models_ready = False
        self.model_loading = False
        self.seg_loading = False
        self.start_time = 0
        self.save_job = None
        self.input_pic = None
        self.output_pic = None
        self.input_busy_visual = False
        self.crop_box = None
        self.seg_box = None
        self.crop_segmenter = None
        self.manual_points = []
        self.input_box = None
        self.cropping = False
        self.sd_rec = ctk.BooleanVar(value=True)
        self.esrgan_out = ctk.BooleanVar(value=False)
        self.esrgan_orig = ctk.BooleanVar(value=False)
        self.full_out = ctk.BooleanVar(value=False)
        self.auto_crop = ctk.BooleanVar(value=False)
        self.apply_meta = ctk.BooleanVar(value=True)
        self.stop_requested = threading.Event()
        self.closing = False
        self.autosave = ctk.BooleanVar(value=True)
        self.model_var = ctk.StringVar(value='')
        self.img_cls = ctk.StringVar(value='NONE')
        self.gender = ctk.StringVar(value='NONE')
        self.age = ctk.StringVar(value='NONE')
        self.view = ctk.StringVar(value='NONE')
        self.prompt = ctk.StringVar(value='')
        self.cfg_open = False
        self.cfg_files = []
        self.cfg_name = str(DEFAULT_JSON.relative_to(BASE_DIR)).replace('\\', '/')
        self.cfg_path = DEFAULT_JSON
        self.config = {}
        self.config_manager = ConfigManager(BASE_DIR, DEFAULT_JSON)
        self.loaded_loras = []
        self.loaded_embeddings = set()
        self.show_orig = False
        self.mask_only = False
        self.pipe_lock = threading.Lock()
        self.chain_jobs = []
        self.chain_stage = None
        self.chain_output = None
        self.chain_control = None
        self.chain_notice = None
        self.chain_reload = False
        self.chain_load_tries = 0
        self.chain_retry_at = 0
        self.model_error = None
        self.load_env()
        self.model_var.set(DEFAULT_MODEL)
        self.protocol('WM_DELETE_WINDOW', self.close_app)
        self.ui()
        self.stdout_redirect, self.stderr_redirect = self.console.create_redirects()
        sys.stdout = self.stdout_redirect
        sys.stderr = self.stderr_redirect
        self.after(100, lambda: self.state('zoomed'))
        self.load_start_cfg()
        if self.model_var.get():
            threading.Thread(target=self.load_models, args=(self.model_var.get(),), daemon=True).start()
        self.start_chain_bridge()

    def start_chain_bridge(self):
        if chain_bridge.serve(self.chain_request):
            print(f'[CHAIN] Listening for Pose Changer on {chain_bridge.HOST}:{chain_bridge.PORT}')
        else:
            print('[CHAIN] Another DiffuVision window already receives Pose Changer results')
        job = chain_bridge.parse_args(sys.argv[1:])
        if job:
            self.chain_jobs.append(job)
        self.after(500, self.chain_tick)

    def chain_request(self, message):
        cmd = message.get('cmd')
        if cmd == 'ping':
            return {'ok': True}
        if cmd == 'offload':
            return self.chain_offload()
        if cmd == 'restore':
            self.schedule(self.chain_reload_model)
            return {'ok': True}
        if cmd == 'state':
            return {'ok': True, 'models_ready': self.models_ready, 'model_loading': self.model_loading, 'processing': self.processing,
                    'chain_stage': self.chain_stage, 'jobs': len(self.chain_jobs), 'notice': self.chain_notice, 'model_error': self.model_error}
        if cmd == 'run':
            image, config = message.get('image'), chain_bridge.resolve_config(message.get('config'))
            if not image or not Path(image).is_file():
                return {'ok': False, 'error': f'Image not found: {image}'}
            if not config.is_file():
                return {'ok': False, 'error': f'Config not found: {config}'}
            control = message.get('control')
            if control and not Path(control).is_file():
                control = None
            self.schedule(self.chain_jobs.append, (image, str(config), control))
            return {'ok': True}
        return {'ok': False, 'error': f'Unknown command: {cmd}'}

    def chain_offload(self):
        # 4 GB VRAM + 16 GB RAM: Pose Changer needs both, so unload the SD pipe fully (parking it in RAM crashes the pose run).
        # It is reloaded automatically when the pose result arrives (or on a 'restore' request).
        if self.processing or self.model_loading or self.chain_stage:
            return {'ok': False, 'busy': True}
        with self.pipe_lock:
            if self.pipe is not None:
                self.unload_pipe()
                self.models_ready = False
                self.chain_reload = True
                print('[CHAIN] Model unloaded • VRAM and RAM freed for Pose Changer')
                self.schedule(self.update_gen_state)
            self.cleanup_gpu()
        return {'ok': True}

    def chain_reload_model(self, force=False):
        if not (self.chain_reload or force) or self.model_loading or self.models_ready or self.processing:
            return
        name = self.model_var.get()
        if name not in MODEL_OPTIONS:
            return
        self.chain_reload = False
        self.model_error = None
        self.model_loading = True
        self.model_menu.configure(state='disabled')
        threading.Thread(target=self.load_models, args=(name,), daemon=True).start()

    def chain_tick(self):
        if self.closing:
            return
        try:
            self.chain_step()
        except Exception as e:
            print(f'[CHAIN ERROR] {e}')
            self.chain_stage = None
            self.chain_output = None
        self.after(400, self.chain_tick)

    def chain_notify(self, text):
        if self.chain_notice != text:
            self.chain_notice = text
            print(text)

    def chain_step(self):
        if self.chain_stage == 'running':
            if not self.processing:
                self.chain_stage = None
            return
        if self.chain_stage == 'generate':
            if self.input_is_busy() or self.cropping:
                return
            self.chain_stage = 'running'
            self.generate()
            if not self.processing:
                self.chain_stage = None
                self.chain_output = None
                self.chain_control = None
                print('[CHAIN] Generation did not start')
            return
        if not self.chain_jobs or self.input_is_busy() or self.manual_mode or self.brush_mode:
            return
        if not self.models_ready:
            if self.model_var.get() not in MODEL_OPTIONS:
                self.chain_notify('[CHAIN] Select a model to run the Pose Changer result')
                return
            if time.time() < self.chain_retry_at:
                return
            if self.chain_load_tries >= 3:
                image_path = self.chain_jobs.pop(0)[0]
                self.chain_load_tries = 0
                print(f'[CHAIN ERROR] Model could not load ({self.model_error}) • skipped {Path(image_path).name}. Free some RAM, then pick the model again.')
                return
            self.chain_load_tries += 1
            self.chain_retry_at = time.time() + 5
            if self.chain_load_tries > 1:
                print(f'[CHAIN] Model load failed ({self.model_error}) • retry {self.chain_load_tries}/3')
            self.chain_reload_model(force=True)
            self.chain_notify('[CHAIN] Loading the inpainting model for the Pose Changer result...')
            return
        self.chain_load_tries = 0
        image_path, config_path, control_path = self.chain_jobs.pop(0)
        self.chain_notice = None
        print(f'[CHAIN] Pose Changer result received: {Path(image_path).name}')
        self.load_config(Path(config_path))
        self.cfg_menu.set(self.rel_disp(self.cfg_path))
        self.print_comments()
        if not self.load_input(image_path):
            return
        self.chain_output = Path(image_path).with_name(f'{Path(image_path).stem}_DiffuVision.png')
        self.chain_control = control_path
        self.chain_stage = 'generate'

    def close_app(self):
        if self.closing:
            return
        self.closing = True
        self.stop_requested.set()
        if self.save_job:
            try:
                self.after_cancel(self.save_job)
            except Exception:
                pass
        if hasattr(self, 'stdout_redirect'):
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
        try:
            self.quit()
            self.destroy()
        finally:
            os._exit(0)

    def open_settings(self):
        from settings import open_settings_popup
        popup = open_settings_popup(self)
        popup.on_save = self.reload_settings

    def reload_settings(self):
        previous_model = self.model_name
        previous_loras = set(getattr(self, 'lora_paths', []))
        previous_embeddings = dict(getattr(self, 'embedding_paths', {}))
        ConfigManager.load_env(BASE_DIR)
        ConfigCTkTheme(self)
        self.load_env()
        self.model_menu.configure(values=list(MODEL_OPTIONS))
        self.model_var.set(DEFAULT_MODEL)
        self.refresh_lora_menu()
        resources_changed = previous_loras != set(self.lora_paths) or previous_embeddings != self.embedding_paths
        if self.models_ready and not self.processing and DEFAULT_MODEL and (previous_model != DEFAULT_MODEL or resources_changed):
            self.models_ready = False
            self.model_changed(DEFAULT_MODEL)

    def ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.left_panel = ctk.CTkFrame(self, fg_color='transparent')
        self.left_panel.grid(row=0, column=0, sticky='nsew', padx=(10, 5), pady=10)
        self.left_panel.grid_rowconfigure(0, weight=1)
        self.left_panel.grid_rowconfigure(1, weight=0)
        self.left_panel.grid_columnconfigure(0, weight=1)
        self.left_frame = ctk.CTkScrollableFrame(self.left_panel)
        self.left_frame.grid(row=0, column=0, sticky='nsew')
        self.left_frame.grid_columnconfigure(0, weight=0)
        self.left_frame.grid_columnconfigure(1, weight=1)
        self.input_label = ctk.CTkLabel(self.left_frame, text='INPUT IMAGE')
        self.input_label.grid(row=0, column=0, sticky='w', padx=4, pady=(0, 4))
        self.mask_button_row = ctk.CTkFrame(self.left_frame, fg_color='transparent')
        self.mask_button_row.grid(row=0, column=1, sticky='e', padx=2, pady=(0, 4))
        self.brush_slider = ctk.CTkSlider(self.mask_button_row, from_=2, to=100, number_of_steps=98, variable=self.brush_size, width=140)
        self.brush_slider.grid(row=0, column=0, sticky='e', padx=(0, 8))
        self.brush_slider.grid_remove()
        self.reload_btn = GradientBtn(self.mask_button_row, text='AUTO', command=self.reload_mask, width=60, height=34, state='disabled')
        self.reload_btn.grid(row=0, column=1, sticky='e', padx=(0, 4))
        self.manual_btn = GradientBtn(self.mask_button_row, text='✎', command=self.toggle_manual_mode, width=34, height=34, state='disabled')
        self.manual_btn.grid(row=0, column=2, sticky='e', padx=4)
        self.brush_btn = GradientBtn(self.mask_button_row, text='🖌', command=self.toggle_brush_mode, width=34, height=34, state='disabled')
        self.brush_btn.grid(row=0, column=3, sticky='e', padx=4)
        self.clear_seg_btn = GradientBtn(self.mask_button_row, text='🗑', command=self.clear_segments, width=34, height=34, state='disabled')
        self.clear_seg_btn.grid(row=0, column=4, sticky='e', padx=4)
        self.mask_only_btn = GradientBtn(self.mask_button_row, text='◐', command=self.toggle_mask_only, width=34, height=34)
        self.mask_only_btn.grid(row=0, column=5, sticky='e', padx=(4, 0))
        self.img_box = ctk.CTkFrame(self.left_frame, corner_radius=0, height=680)
        self.left_frame.grid_rowconfigure(1, minsize=680, weight=0)
        self.img_box.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=2, pady=(0, 8))
        self.img_box.grid_propagate(False)
        self.img_box.grid_rowconfigure(0, weight=1)
        self.img_box.grid_columnconfigure(0, weight=1)
        self.in_canvas = CanvasCTk(self.img_box)
        self.in_canvas.pack(fill='both', expand=True)
        self.ratio_var = ctk.StringVar(value='1:1')
        self.ratio_menu = ctk.CTkOptionMenu(self.img_box, variable=self.ratio_var, values=RATIO_OPTIONS, command=self.ratio_changed, width=104, height=34, corner_radius=6)
        self.ratio_menu.place(relx=1.0, x=-8, y=8, anchor='ne')
        self.reset_btn = GradientBtn(self.img_box, text='🖾', command=self.reset_crop, width=34, height=34)
        self.reset_btn.place(relx=1.0, x=-8, y=48, anchor='ne')
        self.upload_btn = GradientBtn(self.left_frame, text='UPLOAD IMAGE', command=self.upload, height=40)
        self.upload_btn.grid(row=2, column=0, columnspan=2, sticky='ew', padx=2, pady=(0, 6))
        self.prompt_row = ctk.CTkFrame(self.left_frame, fg_color='transparent')
        self.prompt_row.grid(row=3, column=0, columnspan=2, sticky='ew', padx=2, pady=(7, 10))
        self.prompt_row.grid_columnconfigure(0, weight=0)
        self.prompt_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(self.prompt_row, text='ENTER YOUR PROMPT:', anchor='w', width=160).grid(row=0, column=0, sticky='w', padx=(2, 8))
        self.prompt_entry = ctk.CTkEntry(self.prompt_row, textvariable=self.prompt, height=38)
        self.prompt_entry.grid(row=0, column=1, sticky='ew', padx=(0, 2))
        self.prompt_entry.bind('<KeyRelease>', self.prompt_changed)
        self.cfg_box = ctk.CTkFrame(self.left_frame, corner_radius=8)
        self.cfg_box.grid_columnconfigure(0, weight=0)
        self.cfg_box.grid_columnconfigure(1, weight=1)
        self.cfg_box.grid_remove()
        self.preprocessing_row = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.preprocessing_row.grid(row=0, column=0, columnspan=2, sticky='ew', padx=2, pady=(6, 8))
        self.preprocessing_row.grid_columnconfigure(0, weight=1)
        self.preprocessing_row.grid_columnconfigure(1, weight=1)
        self.sd_rec_cb = ctk.CTkCheckBox(self.preprocessing_row, text='Recommended SD inpainting image', variable=self.sd_rec)
        self.sd_rec_cb.grid(row=0, column=0, sticky='w', padx=2, pady=3)
        self.apply_meta_cb = ctk.CTkCheckBox(self.preprocessing_row, text='Apply image class, age, gender and view', variable=self.apply_meta, command=self.toggle_meta_prompts)
        self.apply_meta_cb.grid(row=0, column=1, sticky='w', padx=2, pady=3)
        self.esrgan_orig_cb = ctk.CTkCheckBox(self.preprocessing_row, text='Enhance original image', variable=self.esrgan_orig, command=self.toggle_enhance_orig)
        self.esrgan_orig_cb.grid(row=1, column=0, sticky='w', padx=2, pady=3)
        ctk.CTkLabel(self.cfg_box, text='MODEL:', anchor='w', width=100).grid(row=1, column=0, sticky='w', padx=(4, 8), pady=(0, 8))
        self.model_menu = ctk.CTkOptionMenu(self.cfg_box, variable=self.model_var, values=list(MODEL_OPTIONS.keys()), command=self.model_changed)
        self.model_menu.grid(row=1, column=1, sticky='ew', padx=2, pady=(0, 8))
        ctk.CTkLabel(self.cfg_box, text='LoRA:', anchor='w', width=100).grid(row=2, column=0, sticky='nw', padx=(4, 8), pady=(0, 8))
        self.lora_menu = GradientBtn(self.cfg_box, text='', command=self.toggle_lora_menu, anchor='w', height=34)
        self.lora_menu.grid(row=2, column=1, sticky='ew', padx=2, pady=(0, 4))
        ctk.CTkLabel(self.cfg_box, text='EMBEDDING:', anchor='w', width=100).grid(row=4, column=0, sticky='nw', padx=(4, 8), pady=(0, 8))
        self.embedding_menu = GradientBtn(self.cfg_box, text='', command=self.toggle_emb_menu, anchor='w', height=34)
        self.embedding_menu.grid(row=4, column=1, sticky='ew', padx=2, pady=(0, 4))
        self.lora_panel = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.lora_panel.grid(row=3, column=1, sticky='ew', padx=2, pady=(0, 8))
        self.lora_panel.grid_remove()
        self.embedding_panel = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.embedding_panel.grid(row=5, column=1, sticky='ew', padx=2, pady=(0, 8))
        self.embedding_panel.grid_remove()
        self.refresh_lora_menu()
        self.meta_row = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.meta_row.grid(row=6, column=0, columnspan=2, sticky='ew', padx=2, pady=(0, 8))
        self.meta_row.grid_columnconfigure(0, weight=0)
        self.meta_row.grid_columnconfigure(1, weight=1)
        self.meta_row.grid_columnconfigure(2, weight=0)
        self.meta_row.grid_columnconfigure(3, weight=1)
        ctk.CTkLabel(self.meta_row, text='IMAGE CLASS:', anchor='w', width=100).grid(row=0, column=0, sticky='w', padx=(2, 8), pady=(0, 5))
        self.image_class_menu = ctk.CTkOptionMenu(self.meta_row, variable=self.img_cls, values=img_classify.image, command=self.prompt_sel_changed)
        self.image_class_menu.grid(row=0, column=1, sticky='ew', padx=(0, 8), pady=(0, 5))
        ctk.CTkLabel(self.meta_row, text='AGE:', anchor='w', width=100).grid(row=0, column=2, sticky='w', padx=(2, 8), pady=(0, 5))
        self.age_menu = ctk.CTkOptionMenu(self.meta_row, variable=self.age, values=['NONE', *img_classify.age], command=self.prompt_sel_changed)
        self.age_menu.grid(row=0, column=3, sticky='ew', padx=(0, 2), pady=(0, 5))
        ctk.CTkLabel(self.meta_row, text='VIEW:', anchor='w', width=100).grid(row=1, column=0, sticky='w', padx=(2, 8))
        self.view_menu = ctk.CTkOptionMenu(self.meta_row, variable=self.view, values=img_classify.view, command=self.prompt_sel_changed)
        self.view_menu.grid(row=1, column=1, sticky='ew', padx=(0, 8))
        ctk.CTkLabel(self.meta_row, text='GENDER:', anchor='w', width=100).grid(row=1, column=2, sticky='w', padx=(2, 8))
        self.gender_menu = ctk.CTkOptionMenu(self.meta_row, variable=self.gender, values=img_classify.gender, command=self.prompt_sel_changed)
        self.gender_menu.grid(row=1, column=3, sticky='ew', padx=(0, 2))
        ctk.CTkLabel(self.cfg_box, text='JSON CONFIG:', anchor='w', width=100).grid(row=7, column=0, sticky='w', padx=(4, 8), pady=(0, 8))
        self.config_row = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.config_row.grid(row=7, column=1, sticky='ew', padx=2, pady=(0, 8))
        self.config_row.grid_columnconfigure(0, weight=1)
        self.config_row.grid_columnconfigure(1, weight=0)
        self.cfg_menu = ctk.CTkOptionMenu(self.config_row, values=[], command=self.config_changed)
        self.cfg_menu.grid(row=0, column=0, sticky='ew', padx=(0, 5))
        self.autosave_btn = GradientBtn(self.config_row, text='💾 ON', command=self.toggle_autosave, height=38, width=105)
        self.autosave_btn.grid(row=0, column=1, sticky='e', padx=(5, 0))
        self.json = JSONTextBox(self.cfg_box, height=220, font_size=12, fg_color='#000000')
        self.json.grid(row=8, column=0, columnspan=2, sticky='ew', padx=2, pady=(0, 8))
        self.json.set_change_callback(self.json_changed)
        self.out_opts = ctk.CTkFrame(self.cfg_box, fg_color='transparent')
        self.out_opts.grid(row=9, column=0, columnspan=2, sticky='ew', padx=2, pady=(0, 6))
        self.out_opts.grid_columnconfigure(0, weight=1)
        self.out_opts.grid_columnconfigure(1, weight=1)
        self.out_opts.grid_columnconfigure(2, weight=1)
        self.esrgan_cb = ctk.CTkCheckBox(self.out_opts, text='Enhance output image', variable=self.esrgan_out)
        self.esrgan_cb.grid(row=0, column=0, sticky='w', padx=2, pady=3)
        self.full_out_cb = ctk.CTkCheckBox(self.out_opts, text='Full image on output', variable=self.full_out)
        self.full_out_cb.grid(row=0, column=1, sticky='w', padx=2, pady=3)
        self.auto_crop_cb = ctk.CTkCheckBox(self.out_opts, text='Auto crop on segment', variable=self.auto_crop, command=self.toggle_auto_crop)
        self.auto_crop_cb.grid(row=0, column=2, sticky='w', padx=2, pady=3)
        self.generate_container = ctk.CTkFrame(self.left_panel, corner_radius=8)
        self.generate_container.grid(row=1, column=0, sticky='ew', pady=(8, 0))
        self.generate_container.grid_columnconfigure(0, weight=1)
        self.generate_row = ctk.CTkFrame(self.generate_container, fg_color='transparent')
        self.generate_row.grid(row=0, column=0, sticky='ew', padx=8, pady=8)
        self.generate_row.grid_columnconfigure(0, weight=0)
        self.generate_row.grid_columnconfigure(1, weight=1)
        self.generate_row.grid_columnconfigure(2, weight=0)
        self.cfg_btn = GradientBtn(self.generate_row, text='CONFIG', command=self.toggle_config, width=70, height=42)
        self.cfg_btn.grid(row=0, column=0, sticky='w', padx=(0, 5))
        self.generate_btn = GradientBtn(self.generate_row, text='GENERATE', command=self.generate, state='disabled', height=42)
        self.generate_btn.grid(row=0, column=1, sticky='ew', padx=5)
        self.chili_btn = GradientBtn(self.generate_row, text='🌶', command=self.chili_generate, state='disabled', width=42, height=42)
        self.chili_btn.grid(row=0, column=2, sticky='e', padx=(5, 0))
        self.right_frame = ctk.CTkFrame(self)
        self.right_frame.grid(row=0, column=1, sticky='nsew', padx=(5, 10), pady=10)
        self.right_frame.grid_rowconfigure(0, weight=1)
        self.right_frame.grid_columnconfigure(0, weight=1)
        self.output_container = ctk.CTkFrame(self.right_frame, corner_radius=6)
        self.output_container.grid(row=0, column=0, sticky='nsew', padx=10, pady=(10, 6))
        self.output_container.grid_rowconfigure(0, weight=1)
        self.output_container.grid_columnconfigure(0, weight=1)
        self.out_canvas = CanvasCTk(self.output_container)
        self.out_canvas.grid(row=0, column=0, sticky='nsew')
        self.swap_btn = GradientBtn(self.output_container, text='⇄', command=self.switch_output_image, width=34, height=34)
        self.swap_btn.place(relx=1.0, x=-8, y=8, anchor='ne')
        self.console = ConsoleTextBox(self.right_frame, height=260, wrap='word', font=('Consolas', 12))
        self.console.grid(row=1, column=0, sticky='ew', padx=10, pady=6)
        self.save_clear_row = ctk.CTkFrame(self.right_frame, fg_color='transparent')
        self.save_clear_row.grid(row=2, column=0, sticky='ew', padx=10, pady=(6, 10))
        self.save_clear_row.grid_columnconfigure(0, weight=1)
        self.save_clear_row.grid_columnconfigure(1, weight=0)
        self.save_clear_row.grid_columnconfigure(2, weight=0)
        self.save_clear_row.grid_columnconfigure(3, weight=0)
        self.save_btn = GradientBtn(self.save_clear_row, text='SAVE IMAGE AS', command=self.save, state='disabled', height=40)
        self.save_btn.grid(row=0, column=0, sticky='ew', padx=(0, 5))
        self.save_mode = ctk.StringVar(value=SAVE_MODES[0])
        self.save_mode_menu = ctk.CTkOptionMenu(self.save_clear_row, variable=self.save_mode, values=SAVE_MODES, state='disabled', width=140, height=40)
        self.save_mode_menu.grid(row=0, column=1, sticky='e', padx=5)
        self.clear_btn = GradientBtn(self.save_clear_row, text='CLEAR', command=self.console.clear, height=40, width=100)
        self.clear_btn.grid(row=0, column=2, sticky='e', padx=(5, 0))
        self.settings_btn = GradientBtn(self.save_clear_row, text='⚙️', command=self.open_settings, height=40, width=46)
        self.settings_btn.grid(row=0, column=3, sticky='e', padx=(5, 0))
        self.in_canvas.bind('<Configure>', lambda e: self.show_input())
        self.in_canvas.bind('<ButtonPress-1>', self.start_crop)
        self.in_canvas.bind('<ButtonPress-3>', self.del_manual_segment)
        self.in_canvas.bind('<B1-Motion>', self.drag_crop)
        self.in_canvas.bind('<ButtonRelease-1>', self.finish_crop)
        self.in_canvas.bind('<B3-Motion>', lambda e: self.brush_stroke(e, 0))
        self.in_canvas.bind('<ButtonRelease-3>', lambda e: self.end_stroke())
        self.in_canvas.bind('<Motion>', self.brush_cursor)
        self.bind('<Control-z>', self.undo_mask)
        self.bind('<Control-y>', self.redo_mask)
        self.bind('<Control-Z>', self.redo_mask)
        self.out_canvas.bind('<Configure>', lambda e: self.show_output())
        self.update_autosave()
        self.show_input()
        self.show_output()
        self.after(80, self.spin_loader)

    @staticmethod
    def normalize_choice(value, valid, fallback='NONE'):
        value = str(value).strip()
        if not value or value.upper() == 'NONE':
            return fallback
        value = value.lower()
        return value if value in valid else fallback

    def set_widget_state(self, state, *widgets):
        for widget in widgets:
            if widget is not None:
                widget.configure(state=state)

    def schedule(self, callback, *args, **kwargs):
        self.after(0, lambda: callback(*args, **kwargs))

    def input_is_busy(self, include_manual=True):
        return any((self.processing, self.model_loading, self.seg_loading, self.class_loading, self.enhance_loading, include_manual and self.manual_loading))

    def spin_loader(self):
        busy = self.input_is_busy()
        if busy != self.input_busy_visual:
            self.input_busy_visual = busy
            self.show_input()
        self.after(80, self.spin_loader)

    def toggle_enhance_orig(self):
        if self.raw_image is None:
            return
        if self.input_is_busy():
            self.esrgan_orig.set(not self.esrgan_orig.get())
            return
        if self.esrgan_orig.get() and self.enhanced_image is None:
            self.enhance_loading = True
            self.update_gen_state()
            threading.Thread(target=self.enhance_worker, daemon=True).start()
        else:
            self.set_original()

    def enhance_worker(self):
        try:
            self.enhanced_image = enhance(self.raw_image, logger=self.console.log).resize(self.raw_image.size, Image.LANCZOS)
            print(f'[ENHANCE] Original enhanced • {self.raw_image.width}x{self.raw_image.height}')
        except Exception as e:
            print(f'[ENHANCE ERROR] {e}')
            self.schedule(self.esrgan_orig.set, False)
        finally:
            self.enhance_loading = False
            self.schedule(self.set_original)

    def set_original(self):
        if self.manual_mode:
            self.disable_manual_mode()
        self.original_image = (self.enhanced_image if self.esrgan_orig.get() else self.raw_image).copy()
        self.input_image = self.original_image.copy()
        self.sd_input_image = None
        self.show_input()
        self.update_gen_state()

    def toggle_auto_crop(self):
        if self.auto_crop.get():
            self.full_out.set(True)

    def toggle_config(self):
        self.cfg_open = not self.cfg_open
        if self.cfg_open:
            self.cfg_box.grid(row=4, column=0, columnspan=2, sticky='ew', padx=2, pady=(0, 8))
            self.cfg_btn.configure(fg_color='#3c8dbc', hover_color='#3279a3')
            self.after(50, lambda: self.left_frame._parent_canvas.yview_moveto(1.0))
        else:
            self.cfg_box.grid_remove()
            self.cfg_btn.configure(fg_color=ctk.ThemeManager.theme['CTkButton']['fg_color'], hover_color=ctk.ThemeManager.theme['CTkButton']['hover_color'])

    def refresh_multi_menu(self, paths, selected, panel_name, button, label, callback):
        if not hasattr(self, panel_name):
            return
        panel = getattr(self, panel_name)
        for widget in panel.winfo_children():
            widget.destroy()
        variables = {}
        for row, path in enumerate(paths):
            variable = ctk.BooleanVar(value=path in selected)
            variables[path] = variable
            ctk.CTkCheckBox(panel, text=Path(path).stem, variable=variable, command=lambda path=path, variable=variable: callback(path, variable)).grid(row=row, column=0, sticky='w', padx=4, pady=2)
        button.configure(text=f'{sum(variable.get() for variable in variables.values())} {label} selected [Select]')

    def refresh_lora_menu(self):
        self.refresh_multi_menu(self.lora_paths, self.selected_loras, 'lora_panel', self.lora_menu, 'LoRA', self.lora_changed)
        self.refresh_multi_menu(self.embedding_paths, self.selected_embeddings, 'embedding_panel', self.embedding_menu, 'Embedding', self.embedding_changed)

    def toggle_lora_menu(self):
        self.toggle_multi_menu(self.lora_panel)

    def toggle_emb_menu(self):
        self.toggle_multi_menu(self.embedding_panel)

    @staticmethod
    def toggle_multi_menu(panel):
        if panel.winfo_ismapped():
            panel.grid_remove()
        else:
            panel.grid()

    @staticmethod
    def update_selection(selected, path, variable):
        if variable.get():
            selected.add(path)
        else:
            selected.discard(path)

    def lora_changed(self, path, variable):
        if self.processing:
            variable.set(path in self.selected_loras)
            return
        self.update_selection(self.selected_loras, path, variable)
        self.apply_loras()
        self.refresh_lora_menu()

    def embedding_changed(self, path, variable):
        self.update_selection(self.selected_embeddings, path, variable)
        self.refresh_lora_menu()

    def activate_loras(self, pipe, loaded_loras):
        if pipe is None or not loaded_loras:
            return
        names = [name for path, name in loaded_loras if path in self.selected_loras]
        if names:
            pipe.enable_lora()
            pipe.set_adapters(names)
        else:
            pipe.disable_lora()

    def apply_loras(self):
        self.activate_loras(self.pipe, self.loaded_loras)

    def update_gen_state(self):
        if self.processing:
            self.generate_btn.configure(state='normal', text='STOP GENERATING', command=self.stop_generation)
            self.chili_btn.configure(state='disabled')
            return
        state = 'normal' if self.models_ready and self.original_image is not None and not self.input_is_busy() else 'disabled'
        self.generate_btn.configure(state=state, text='GENERATE', command=self.generate)
        self.chili_btn.configure(state=state)

    def chili_generate(self):
        if self.processing:
            return
        try:
            payload = open_payload(CHILI_BIN)
            self.generate(config_override=dict(payload))
        except Exception:
            print('[STOP] Nyaaahhh~ I don\'t want the chili! It\'s too spicy for me ⸜(｡˃ ᵕ ˂ )⸝♡')

    def stop_generation(self):
        if not self.processing:
            return
        self.stop_requested.set()
        print('[STOP] Stopping...')
        self.generate_btn.configure(state='disabled', text='STOPPING...')

    def check_stop(self):
        if self.stop_requested.is_set():
            raise GenerationStopped()

    def reset_preview_state(self):
        self.mask_image = None
        self.mask_src = None
        self.sd_input_image = None
        self.output_image = None
        self.show_orig = False

    def refresh_crop_ui(self, *, allow_reload=True):
        self.reload_btn.configure(state='normal' if self.original_image is not None and not self.processing and allow_reload else 'disabled')
        self.update_manual_btns()
        self.update_crop_state()
        self.update_gen_state()

    def update_crop_state(self):
        state = 'normal' if self.original_image is not None and not self.processing and not self.seg_loading and not self.manual_loading else 'disabled'
        if self.manual_mode or self.brush_mode:
            state = 'disabled'
        self.reset_btn.configure(state=state)
        self.ratio_menu.configure(state=state)
        self.update_manual_btns()

    def load_env(self):
        global MODEL_OPTIONS, DEFAULT_MODEL
        MODEL_OPTIONS, DEFAULT_MODEL, self.lora_paths, self.embedding_paths, self.start_cfg, autosave = self.config_manager.read_settings(MODEL_DIR)
        self.selected_loras = set(self.lora_paths)
        self.selected_embeddings = set(self.embedding_paths)
        if not MODEL_OPTIONS:
            print(f'[MODEL ERROR] Missing inpainting models: no .safetensors files found in {MODEL_DIR} or configured SD_INPAINT_MODEL paths.')
        self.autosave.set(autosave)

    def write_env(self):
        self.config_manager.write_env_settings(self.cfg_path, self.autosave.get())

    def rel_disp(self, path):
        return self.config_manager.relative_path(path)

    def refresh_cfgs(self):
        self.cfg_files = self.config_manager.list_configs(BASE_DIR)
        values = [self.rel_disp(p) for p in self.cfg_files]
        fallback = self.rel_disp(DEFAULT_JSON)
        self.cfg_menu.configure(values=values if values else [fallback])

    def load_start_cfg(self):
        self.refresh_cfgs()
        candidates = self.cfg_files.copy()
        target = self.start_cfg
        if not target.exists() or target.suffix.lower() != '.json':
            target = DEFAULT_JSON if DEFAULT_JSON.exists() else candidates[0] if candidates else target
        if target not in candidates and target.exists():
            candidates.append(target)
            candidates = sorted(candidates, key=lambda p: p.name.lower())
            self.cfg_files = candidates
            self.cfg_menu.configure(values=[self.rel_disp(p) for p in candidates])
        if target.exists():
            self.load_config(target)
            self.cfg_menu.set(self.rel_disp(target))
            self.print_comments()
        self.update_autosave()
        self.write_env()

    def print_comments(self):
        try:
            data = json.loads(self.json.get('1.0', 'end').strip())
        except Exception:
            return
        for key, value in data.items():
            if key.startswith('c') and (key == 'c' or key[1:].isdigit()):
                print(f'➤ {value}')

    def config_changed(self, choice):
        if self.input_is_busy(include_manual=False):
            return
        target = BASE_DIR / choice
        if not target.exists():
            return
        try:
            self.load_config(target)
            self.print_comments()
            self.write_env()
        except Exception as e:
            print(f'[CONFIG ERROR] {e}')

    def toggle_autosave(self):
        if self.processing:
            return
        self.autosave.set(not self.autosave.get())
        self.update_autosave()
        self.write_env()
        if self.autosave.get():
            self.save_json()

    def update_autosave(self):
        if not hasattr(self, 'autosave_btn'):
            return
        if self.autosave.get():
            self.autosave_btn.configure(text='💾 ON', fg_color='#1f8f3a', hover_color='#176b2c')
        else:
            self.autosave_btn.configure(text='💾 OFF', fg_color='#666666', hover_color='#555555')

    def cleanup_gpu(self):
        clear_gpu(synchronize=True)

    def load_config(self, path):
        self.config, self.cfg_path = self.config_manager.load_config(path)
        self.cfg_name = self.rel_disp(self.cfg_path)
        self.json.delete('1.0', 'end')
        self.json.insert('1.0', json.dumps(self.config, indent=4, ensure_ascii=False))
        self.prompt.set(str(self.config.get('positive_prompt', '')))
        print(f'[CONFIG] Loaded {Path(self.cfg_name).name}')

    def prompt_changed(self, event=None):
        text = self.json.get('1.0', 'end').strip()
        if not text:
            return
        try:
            data = json.loads(text)
        except Exception:
            return
        data['positive_prompt'] = self.prompt.get()
        self.config = data
        updated_text = json.dumps(data, indent=4, ensure_ascii=False)
        if text == updated_text:
            return
        self.json.delete('1.0', 'end')
        self.json.insert('1.0', updated_text)

    def json_changed(self, event=None):
        text = self.json.get('1.0', 'end').strip()
        if not text:
            return
        try:
            self.config = self.config_manager.sync_config(self.cfg_path, text, False)
        except Exception as e:
            print(f'[JSON ERROR] {e}')
            return
        if self.save_job:
            try:
                self.after_cancel(self.save_job)
            except Exception:
                pass
        if self.autosave.get():
            self.save_job = self.after(700, self.save_json)

    def save_json(self):
        self.save_job = None
        if not self.autosave.get():
            return
        try:
            text = self.json.get('1.0', 'end').strip()
            self.config = self.config_manager.save_json(self.cfg_path, text, self.autosave.get())
            self.write_env()
            print('[CONFIG] Saved')
        except Exception as e:
            print(f'[JSON ERROR] {e}')

    def sync_config(self):
        text = self.json.get('1.0', 'end').strip()
        self.config = self.config_manager.sync_config(self.cfg_path, text, self.autosave.get())

    def unload_pipe(self):
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        self.model_name = None
        self.dtype = None
        self.cleanup_gpu()

    def restore_pipe(self):
        with self.pipe_lock:
            if self.pipe is None:
                return
            if self.pipe.device.type == DEVICE:
                return
            print(f'[DEVICE] Model → {DEVICE.upper()}')
            if DEVICE == 'cuda' and self.dtype == torch.float16:
                self.pipe.to(DEVICE, dtype=torch.float16)
            else:
                self.pipe.to(DEVICE)
            self.cleanup_gpu()

    def model_changed(self, choice):
        if self.processing or self.model_loading:
            return
        if choice not in MODEL_OPTIONS:
            return
        if self.model_name == choice and self.models_ready:
            return
        self.config_manager.reorder_models(MODEL_OPTIONS.get(choice, ''))
        self.models_ready = False
        self.generate_btn.configure(state='disabled')
        self.model_menu.configure(state='disabled')
        self.model_loading = True
        threading.Thread(target=self.load_models, args=(choice,), daemon=True).start()

    def load_models(self, model_name):
        try:
            model_id = MODEL_OPTIONS.get(model_name, '')
            if not model_id or not Path(model_id).exists():
                raise FileNotFoundError(f'Model "{model_name}" was not found. Add a .safetensors file to the model folder or list it in "SD_INPAINT_MODEL" in .env.')
            self.unload_pipe()
            dtype = torch.float16 if DEVICE == 'cuda' else torch.float32
            print(f'[MODEL] Loading {model_name}')
            pipe = StableDiffusionInpaintPipeline.from_single_file(model_id, torch_dtype=dtype, safety_checker=None, local_files_only=True)
            lora_paths = self.config_manager.discover_loras()
            embedding_paths = self.config_manager.discover_embeddings()
            loaded_loras = []
            for index, lora_path in enumerate(lora_paths):
                lora_name = f'lora_{index}'
                try:
                    pipe.load_lora_weights(lora_path, adapter_name=lora_name)
                    loaded_loras.append((lora_path, lora_name))
                    print(f'[LORA] Loaded: {lora_path}')
                except Exception as error:
                    print(f'[LORA] Not loaded: {lora_path} ({error})')
            self.activate_loras(pipe, loaded_loras)
            for embedding_path, token in embedding_paths.items():
                try:
                    pipe.load_textual_inversion(embedding_path, token=token)
                    print(f'[EMBEDDING] Loaded: {embedding_path}')
                except Exception as error:
                    print(f'[EMBEDDING] Not loaded: {embedding_path} ({error})')
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe = pipe.to(DEVICE)
            pipe.set_progress_bar_config(disable=True)
            pipe.enable_attention_slicing()
            if DEVICE == 'cuda':
                try:
                    pipe.vae.enable_slicing()
                except Exception:
                    pass
            self.pipe = pipe
            self.lora_paths = lora_paths
            self.loaded_loras = loaded_loras
            self.embedding_paths = embedding_paths
            self.loaded_embeddings = set(embedding_paths)
            self.model_name = model_name
            self.dtype = dtype
            self.cleanup_gpu()
            self.models_ready = True
            self.model_loading = False
            print(f'[MODEL] {model_name} ready • {DEVICE.upper()}')
            self.schedule(self.refresh_lora_menu)
            self.schedule(self.model_menu.configure, state='normal')
            self.schedule(self.update_gen_state)
        except Exception as e:
            self.models_ready = False
            self.model_loading = False
            self.seg_loading = False
            self.model_error = str(e) or type(e).__name__
            print(f'[MODEL ERROR] {e}')
            self.cleanup_gpu()
            self.schedule(self.model_menu.configure, state='normal')
            self.schedule(print, f'Model Error: {e}')

    def meta_menus(self):
        return self.image_class_menu, self.gender_menu, self.age_menu, self.view_menu

    def meta_vars(self):
        return self.img_cls, self.gender, self.age, self.view

    def set_detected(self, variable, menu, value):
        variable.set(value)
        menu.configure(state='normal')

    def prep_image(self, path):
        image, had_alpha = flatten_alpha(ImageOps.exif_transpose(load_image(path)))
        if had_alpha:
            print('[PREPROCESS] Alpha background filled')
        return image

    def classify_upload(self, image):
        try:
            print('[CLASSIFY] Classifying image...')
            classification = img_classify.classify_image(image)
            best_class = self.normalize_choice(classification.get('best_class', ''), img_classify.image)
            self.schedule(self.set_detected, self.img_cls, self.image_class_menu, best_class)
            detected_gender = self.normalize_choice(img_classify.predict_gender(image)[0], img_classify.gender)
            self.schedule(self.set_detected, self.gender, self.gender_menu, detected_gender)
            age_result = img_classify.predict_age(image)
            view_result = img_classify.predict_view(image)
            self.cleanup_gpu()
            detected_age = self.normalize_choice(age_result[0], ['NONE', *img_classify.age])
            self.schedule(self.set_detected, self.age, self.age_menu, detected_age)
            detected_view = self.normalize_choice(view_result[0], img_classify.view)
            self.schedule(self.set_detected, self.view, self.view_menu, detected_view)
            print(f'[CLASSIFY] Class: {best_class.upper()}, Gender: {detected_gender.upper()}, Age: {detected_age.upper()}, View: {detected_view.upper()}')
            print('[CLASSIFY] Classification finished')
            self.schedule(self.set_widget_state, 'normal', *self.meta_menus())
        except Exception as e:
            self.schedule(print, f'Image Classification Error: {e}')
            self.schedule(self.set_widget_state, 'normal', *self.meta_menus())
            for variable in self.meta_vars():
                self.schedule(variable.set, 'NONE')
            print(f'[CLASSIFY ERROR] {e}')
        finally:
            self.class_loading = False
            if self.esrgan_orig.get():
                self.schedule(self.toggle_enhance_orig)
            self.schedule(self.update_gen_state)
            self.schedule(self.update_crop_state)

    def upload(self):
        if self.input_is_busy() or self.manual_mode:
            return
        path = filedialog.askopenfilename(title='Select input image', filetypes=[('Images', '*.png *.jpg *.jpeg *.webp *.bmp *.avif')])
        if not path:
            return
        self.load_input(path)

    def load_input(self, path):
        try:
            image = self.prep_image(path)
            self.input_path = path
            self.img_name = Path(path).name
            self.cropping = False
            self.original_image = image.copy()
            self.raw_image = image.copy()
            self.enhanced_image = None
            self.ratio_var.set('FREE')
            self.crop_box = self.crop_to_ratio('FREE')
            self.input_image = image.copy()
            self.reset_preview_state()
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.class_loading = True
            for variable in self.meta_vars():
                variable.set('NONE')
            self.set_widget_state('disabled', *self.meta_menus(), self.save_btn, self.save_mode_menu, self.generate_btn)
            self.set_widget_state('normal', self.reload_btn, self.manual_btn, self.clear_seg_btn, self.reset_btn)
            self.show_input()
            self.show_output()
            print(f'[IMAGE] Loaded {self.img_name} • {image.width}x{image.height}')
            threading.Thread(target=self.classify_upload, args=(image.copy(),), daemon=True).start()
            return True
        except Exception as e:
            print(f'[IMAGE ERROR] {e}')
            return False

    def build_prompts(self, config, selected_class, selected_gender, selected_age, selected_view, apply_class_gender):
        positive_prompt = str(config.get('positive_prompt', '')).strip()
        negative_prompt = str(config.get('negative_prompt', '')).strip()
        if not apply_class_gender:
            return positive_prompt, negative_prompt
        class_prompts = {'NONE': ('', '')}
        for class_name in img_classify.image[1:]:
            class_prompts[class_name] = (class_name, ', '.join(other for other in img_classify.image[1:] if other != class_name))
        selected_class = self.normalize_choice(selected_class, img_classify.image)
        selected_gender = self.normalize_choice(selected_gender, img_classify.gender)
        selected_age = self.normalize_choice(selected_age, img_classify.age)
        selected_view = self.normalize_choice(selected_view, img_classify.view)
        gender_append = '' if selected_gender == 'NONE' else selected_gender
        age_append = '' if selected_age == 'NONE' else selected_age
        view_append = '' if selected_view == 'NONE' else selected_view
        class_positive, class_negative = class_prompts.get(selected_class, ('', ''))
        person_prefix = ' '.join(part for part in (view_append, gender_append, age_append) if part)
        if person_prefix:
            positive_prompt = f'{person_prefix}, {positive_prompt}' if positive_prompt else person_prefix
        if class_positive:
            positive_prompt = f'{class_positive} {positive_prompt}' if positive_prompt else class_positive
        if class_negative:
            negative_prompt = f'{class_negative}, {negative_prompt}' if negative_prompt else class_negative
        return positive_prompt, negative_prompt

    def log_actual_prompts(self):
        positive_prompt, negative_prompt = self.build_prompts(self.config, self.img_cls.get(), self.gender.get(), self.age.get(), self.view.get(), True)
        print(f'[PROMPT] Positive: {positive_prompt}')
        print(f'[PROMPT] Negative: {negative_prompt}')

    def prompt_sel_changed(self, choice):
        if self.processing or not self.apply_meta.get():
            return
        self.log_actual_prompts()

    def toggle_meta_prompts(self):
        if self.apply_meta.get():
            self.log_actual_prompts()

    def generate(self, config_override=None):
        if self.processing:
            return
        if self.model_loading or self.seg_loading:
            print('[BUSY] Models loading')
            return
        if self.class_loading:
            print('[BUSY] Classification running')
            return
        if not self.models_ready:
            print('[MODEL] Model not ready')
            return
        if self.manual_mode:
            self.disable_manual_mode()
        if self.original_image is None:
            print('[IMAGE] No image')
            return
        if config_override is None:
            try:
                self.sync_config()
            except Exception as e:
                print(f'[CONFIG ERROR] {e}')
                return
        self.gen_count += 1
        generation_id = self.gen_count
        mask = self.mask_image.copy() if self.has_valid_mask(self.mask_image) else None
        if mask is None:
            self.push_undo()
        if mask is None and self.auto_crop.get():
            self.crop_box = None
            self.sd_input_image = None
        source = self.sd_input_image.copy() if self.sd_input_image is not None else None
        if mask is None:
            self.mask_src = None
        elif self.mask_src == 'manual':
            print('[SEGMENT] Manual segment available • skipping auto segment')
        elif self.mask_src == 'auto':
            print('[SEGMENT] Auto segment available • reusing existing mask')
        else:
            print('[SEGMENT] Existing mask available • skipping auto segment')
        original_image = self.original_image.copy()
        crop_box = self.crop_or_full()
        config = dict(config_override) if config_override is not None else dict(self.config)
        selected_class = self.img_cls.get()
        selected_gender = self.gender.get()
        selected_age = self.age.get()
        selected_view = self.view.get()
        apply_class_gender = bool(self.apply_meta.get())
        # Chained Pose Changer results keep their full resolution: only the masked area changes.
        full_image_output = bool(self.full_out.get()) or self.chain_output is not None
        self.stop_requested.clear()
        esrgan_output = bool(self.esrgan_out.get())
        autosave = bool(self.autosave.get())
        self.processing = True
        self.output_image = None
        self.show_orig = False
        self.set_widget_state('disabled', self.generate_btn, self.upload_btn, self.reload_btn, self.manual_btn, self.save_btn, self.save_mode_menu, self.model_menu, *self.meta_menus(), self.ratio_menu)
        self.start_time = time.time()
        self.show_output()
        print(f'[GENERATION] Generation {generation_id} start')
        self.after(0, self.update_gen_state)
        threading.Thread(target=self.worker, args=(source, mask, original_image, crop_box, config, selected_class, selected_gender, selected_age, selected_view, apply_class_gender, full_image_output, esrgan_output, autosave, generation_id), daemon=True).start()

    def chain_pose_generate(self, control_path, crop_box, positive_prompt, negative_prompt, init, mask, steps, cfg, strength, generator, w, h, progress, config):
        # Pose Changer result: plain inpainting would redraw limbs inside the mask in a random pose,
        # so condition on the same OpenPose skeleton. from_pipe shares the loaded SD weights (only ControlNet is added).
        with Image.open(control_path) as file:
            control = file.convert('RGB')
        control = control.crop(pixel_box(crop_box, control.size)).resize((w, h), Image.LANCZOS)
        print('[CHAIN] Keeping the new pose • OpenPose ControlNet')
        try:
            controlnet = ControlNetModel.from_pretrained(CONTROLNET_OPENPOSE, torch_dtype=self.dtype, local_files_only=True)
        except Exception:
            controlnet = ControlNetModel.from_pretrained(CONTROLNET_OPENPOSE, torch_dtype=self.dtype)
        pipe = None
        try:
            pipe = StableDiffusionControlNetInpaintPipeline.from_pipe(self.pipe, controlnet=controlnet)
            pipe.set_progress_bar_config(disable=True)
            # SD + ControlNet together overflow 4 GB VRAM into slow shared memory: keep only the active model on the GPU.
            if DEVICE == 'cuda':
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(DEVICE)
            with torch.inference_mode():
                result = pipe(prompt=positive_prompt, negative_prompt=negative_prompt, image=init, mask_image=mask, control_image=control,
                              controlnet_conditioning_scale=float(config.get('openpose_strength', 1.0)), num_inference_steps=steps,
                              guidance_scale=cfg, strength=strength, generator=generator, width=w, height=h, callback_on_step_end=progress)
            return result.images[0].convert('RGB')
        finally:
            if pipe is not None:
                try:
                    pipe.remove_all_hooks()
                except Exception:
                    pass
            del pipe, controlnet
            self.cleanup_gpu()
            self.restore_pipe()

    def composite_mask(self, base, generated, mask):
        if generated.size != base.size:
            generated = generated.resize(base.size, Image.LANCZOS)
        if mask.size != base.size:
            mask = mask.resize(base.size, Image.Resampling.NEAREST)
        return Image.composite(generated, base, mask).convert('RGB')

    def apply_embeddings(self, prompt):
        tokens = {path: token for path, token in self.embedding_paths.items() if path in self.loaded_embeddings}
        blocked = {token.lower() for path, token in tokens.items() if path not in self.selected_embeddings}
        parts = [part.strip() for part in prompt.split(',') if part.strip() and part.strip().lower() not in blocked]
        present = {part.lower() for part in parts}
        added = [token for path, token in tokens.items() if path in self.selected_embeddings and token.lower() not in present]
        return ', '.join((*added, *parts))

    def worker(self, source, mask, original_image, crop_box, config, selected_class, selected_gender, selected_age, selected_view, apply_class_gender, full_image_output, esrgan_output, autosave, generation_id):
        try:
            steps = int(config.get('steps'))
            cfg = float(config.get('cfg'))
            strength = float(config.get('strength'))
            seed = int(config.get('seed', -1))
            cfg_rescale = float(config.get('cfg_rescale'))
            positive_prompt, negative_prompt = self.build_prompts(config, selected_class, selected_gender, selected_age, selected_view, apply_class_gender)
            negative_prompt = self.apply_embeddings(negative_prompt)
            if source is None:
                print('[PREPROCESS] Preprocessing...')
                source = self.prep_input(original_image)
            else:
                source = source.copy()
            if not self.has_valid_mask(mask):
                self.seg_loading = True
                self.after(0, self.update_crop_state)
                print('[SEGMENT] No input preview segment found • running auto segment...')
                mask = self.make_mask(source, config)
                if self.auto_crop.get():
                    source, mask = self.auto_crop_mask(mask, config)
                    crop_box = self.crop_box
                self.mask_image = mask.copy()
                self.mask_src = 'auto'
                self.after(0, self.show_input)
                self.seg_loading = False
                self.after(0, self.update_crop_state)
            elif mask.size != source.size:
                print(f'[SEGMENT] Reusing {self.mask_src or "existing"} segment • resizing mask to processed input')
                mask = mask.resize(source.size, Image.Resampling.NEAREST)
                self.mask_image = mask.copy()
            if np.asarray(mask, dtype=np.uint8).max() < 10:
                raise RuntimeError('No selected segmentation area was detected by segdinosam2.')
            self.check_stop()
            w, h = self.generation_size(*source.size)
            init = source.resize((w, h), Image.LANCZOS)
            mask = mask.resize((w, h), Image.Resampling.NEAREST)
            self.check_stop()
            if seed == -1:
                seed = torch.randint(0, 2 ** 32 - 1, (1,), device='cpu').item()
            generator = torch.Generator(device=DEVICE).manual_seed(seed)
            if self.pipe is None:
                raise RuntimeError('Selected diffusion model is not loaded.')
            print(f'[SEED] {seed}')
            self.restore_pipe()
            scheduler_config = dict(self.pipe.scheduler.config)

            def progress(pipe, step_index, timestep, callback_kwargs):
                self.check_stop()
                step = step_index + 1
                elapsed = time.time() - self.start_time
                remaining = max(0, (steps - step) * (elapsed / max(step, 1)))
                percent = int(step / steps * 100)
                bar_len = 30
                filled = round(percent / 100 * bar_len)
                bar = f'{"█" * filled}{"░" * (bar_len - filled)}'
                self.console.log(f'[{bar}] {percent:3d}% | {step}/{steps} | [{self.time_text(elapsed)}<{self.time_text(remaining)}]', live=True)
                return callback_kwargs

            print(f'[GENERATION] Generating {w}x{h}...')
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(scheduler_config)
            control_path = self.chain_control
            if control_path:
                generated = self.chain_pose_generate(control_path, crop_box, positive_prompt, negative_prompt, init, mask, steps, cfg, strength, generator, w, h, progress, config)
            else:
                with torch.inference_mode():
                    result = self.pipe(prompt=positive_prompt, negative_prompt=negative_prompt, image=init, mask_image=mask, num_inference_steps=steps, guidance_scale=cfg, strength=strength, generator=generator, width=w, height=h, callback_on_step_end=progress, guidance_rescale=cfg_rescale)
                generated = result.images[0].convert('RGB')
                del result
            self.check_stop()
            generated = self.composite_mask(init, generated, mask)
            if esrgan_output:
                generated = enhance(generated, output=True, logger=self.console.log)
            self.check_stop()
            if full_image_output:
                final_image = self.overlay_crop(original_image, generated, crop_box, mask)
            else:
                final_image = self.resize_output(generated)
            elapsed = time.time() - self.start_time
            chain_output, self.chain_output = self.chain_output, None

            def finish_generation():
                self.output_image = final_image
                self.show_orig = False
                self.show_output()
                self.save_btn.configure(state='normal')
                self.save_mode_menu.configure(state='normal')
                if chain_output is not None:
                    try:
                        final_image.convert('RGB').save(chain_output)
                        print(f'[CHAIN] Saved {chain_output}')
                    except Exception as e:
                        print(f'[CHAIN ERROR] Save failed: {e}')
                elif autosave:
                    self.save()

            self.after(0, finish_generation)
            print(f'\n[GENERATION] Generation {generation_id} done • {self.time_text(elapsed)}')
        except GenerationStopped:
            print(f'[GENERATION] Generation {generation_id} stopped')
        except Exception as e:
            print(f'[GENERATION ERROR] Generation {generation_id}: {e}')
            self.schedule(print, f'Generation Error: {e}')
        finally:
            self.chain_output = None
            self.chain_control = None
            self.processing = False
            self.stop_requested.clear()
            self.seg_loading = False
            self.cleanup_gpu()
            self.schedule(self.update_gen_state)
            self.schedule(self.reload_btn.configure, state='normal' if self.original_image is not None and not self.seg_loading else 'disabled')
            self.schedule(self.update_crop_state)
            self.schedule(self.set_widget_state, 'normal', self.upload_btn, self.model_menu, *self.meta_menus(), self.ratio_menu)

    def time_text(self, seconds):
        seconds = max(0, int(seconds))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'
        return f'{minutes:02d}:{seconds:02d}'

    @staticmethod
    def canvas_size(canvas):
        return max(1, canvas.winfo_width()), max(1, canvas.winfo_height())

    def fit_to_canvas(self, canvas, image):
        canvas_w, canvas_h = self.canvas_size(canvas)
        fitted = ImageOps.contain(image, (canvas_w, canvas_h), method=Image.Resampling.LANCZOS)
        return fitted, (canvas_w - fitted.width) // 2, (canvas_h - fitted.height) // 2

    def show_input(self):
        if not hasattr(self, 'in_canvas'):
            return
        self.in_canvas.delete('all')
        image = self.input_image if self.input_image is not None else self.original_image
        if image is None:
            self.input_box = None
            canvas_w, canvas_h = self.canvas_size(self.in_canvas)
            self.in_canvas.create_text(canvas_w // 2, canvas_h // 2, text='Upload Image', fill='#888888', font=('Segoe UI', 22))
            self.update_crop_state()
            return
        fitted, x, y = self.fit_to_canvas(self.in_canvas, image)
        self.input_box = (x, y, fitted.width, fitted.height)
        if self.mask_image is not None:
            display_mask = self.view_mask(image, fitted.size)
            if self.mask_only:
                fitted = Image.composite(Image.new('RGB', fitted.size, (255, 255, 255)), Image.new('RGB', fitted.size, (0, 0, 0)), display_mask)
            else:
                overlay = Image.new('RGBA', fitted.size, (0, 0, 0, 0))
                red = Image.new('RGBA', fitted.size, (255, 0, 0, 90))
                overlay = Image.composite(red, overlay, display_mask)
                fitted = Image.alpha_composite(fitted.convert('RGBA'), overlay).convert('RGB')
        if self.input_is_busy():
            fitted = ImageEnhance.Brightness(fitted).enhance(0.45)
        self.input_pic = ImageTk.PhotoImage(fitted)
        self.in_canvas.create_image(x, y, anchor='nw', image=self.input_pic)
        self.draw_crop_overlay()
        if self.input_is_busy():
            self.play_gif(LOADING_GIF, x=(x + fitted.width / 2), y=(y + fitted.height / 2), anchor='center', speed=1.2)
        else:
            self.stop_gif(LOADING_GIF)
        self.update_crop_state()

    def show_output(self):
        if not hasattr(self, 'out_canvas'):
            return
        self.out_canvas.delete('all')
        comparison_image = self.original_image if self.full_out.get() else self.sd_input_image
        image = comparison_image if self.show_orig else self.output_image
        if image is None:
            canvas_w, canvas_h = self.canvas_size(self.out_canvas)
            if self.processing and self.original_image is not None:
                fitted, x, y = self.fit_to_canvas(self.out_canvas, self.original_image)
                fitted = ImageEnhance.Brightness(fitted).enhance(0.25).filter(ImageFilter.GaussianBlur(6))
                self.output_pic = ImageTk.PhotoImage(fitted)
                self.out_canvas.create_image(x, y, anchor='nw', image=self.output_pic)
                self.play_gif(LOADING_GIF, self.out_canvas, canvas_w / 2, canvas_h / 2, speed=1.2)
            else:
                self.stop_gif(LOADING_GIF, self.out_canvas)
                label = 'Waiting to generate...' if self.original_image is not None else 'Output Image'
                self.out_canvas.create_text(canvas_w // 2, canvas_h // 2, text=label, fill='#888888', font=('Segoe UI', 18))
            return
        self.stop_gif(LOADING_GIF, self.out_canvas)
        fitted, x, y = self.fit_to_canvas(self.out_canvas, image)
        self.output_pic = ImageTk.PhotoImage(fitted)
        self.out_canvas.create_image(x, y, anchor='nw', image=self.output_pic)

    def toggle_mask_only(self):
        self.mask_only = not self.mask_only
        active = ctk.ThemeManager.theme['CTkButton']
        self.mask_only_btn.configure(fg_color='#3c8dbc' if self.mask_only else active['fg_color'], hover_color='#3279a3' if self.mask_only else active['hover_color'])
        self.show_input()

    def switch_output_image(self):
        if self.output_image is None and self.original_image is None and self.sd_input_image is None:
            return
        self.show_orig = not self.show_orig
        self.show_output()

if __name__ == '__main__':
    app = App()
    app.mainloop()