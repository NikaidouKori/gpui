//! Interactive Liquid Glass playground for GPUI's Windows DirectX backdrop shader.
//! The Liquid Glass shader is ported from 0kzh/glisse (https://github.com/0kzh/glisse, MIT);
//! the example's LiquidToggle and LiquidSlider damped spring drag physics are adapted from
//! Kyant0/AndroidLiquidGlass (https://github.com/Kyant0/AndroidLiquidGlass, Apache-2.0).

use std::time::Instant;

use gpui::{
    App, Bounds, BoxShadow, Context, Hsla, LiquidGlass, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, Pixels, Point, SharedString, Window, WindowBounds, WindowOptions,
    div, hsla, linear_color_stop, linear_gradient, pattern_slash, point, prelude::*, px, rgb, size,
};
use gpui_platform::application;

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp_hsla(a: Hsla, b: Hsla, t: f32) -> Hsla {
    hsla(
        lerp(a.h, b.h, t),
        lerp(a.s, b.s, t),
        lerp(a.l, b.l, t),
        lerp(a.a, b.a, t),
    )
}

/// Critically/under-damped spring matching Compose's `spring(dampingRatio, stiffness)`.
#[derive(Clone, Debug)]
struct Spring {
    value: f32,
    target: f32,
    velocity: f32,
    damping_ratio: f32,
    stiffness: f32,
    threshold: f32,
}

impl Spring {
    fn new(initial: f32, damping_ratio: f32, stiffness: f32, threshold: f32) -> Self {
        Self {
            value: initial,
            target: initial,
            velocity: 0.0,
            damping_ratio,
            stiffness,
            threshold,
        }
    }

    fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    fn is_settled(&self) -> bool {
        (self.value - self.target).abs() <= self.threshold
            && self.velocity.abs() <= self.threshold * 10.0
    }

    /// Advances the spring by `dt` seconds using sub-stepped semi-implicit Euler integration.
    /// Returns `true` if still animating.
    fn step(&mut self, dt: f32) -> bool {
        if self.is_settled() {
            self.value = self.target;
            self.velocity = 0.0;
            return false;
        }
        let dt = dt.clamp(0.0, 0.05);
        let substeps = 4;
        let h = dt / substeps as f32;
        let c = 2.0 * self.damping_ratio * self.stiffness.sqrt();

        for _ in 0..substeps {
            let force = -self.stiffness * (self.value - self.target) - c * self.velocity;
            self.velocity += force * h;
            self.value += self.velocity * h;
        }

        if self.is_settled() {
            self.value = self.target;
            self.velocity = 0.0;
            false
        } else {
            true
        }
    }
}

/// Port of AndroidLiquidGlass's `DampedDragAnimation`.
#[derive(Clone, Debug)]
struct DampedDragState {
    min: f32,
    max: f32,
    pressed_scale: f32,
    value: Spring,
    drag_velocity: Spring,
    press_progress: Spring,
    scale_x: Spring,
    scale_y: Spring,
    pending_release: bool,
}

impl DampedDragState {
    fn new(initial: f32, min: f32, max: f32) -> Self {
        let span = (max - min).max(1e-4);
        Self {
            min,
            max,
            pressed_scale: 1.5,
            value: Spring::new(initial, 1.0, 1000.0, span * 0.001),
            drag_velocity: Spring::new(0.0, 0.5, 300.0, 0.01),
            press_progress: Spring::new(0.0, 1.0, 1000.0, 0.001),
            scale_x: Spring::new(1.0, 0.6, 250.0, 0.001),
            scale_y: Spring::new(1.0, 0.7, 250.0, 0.001),
            pending_release: false,
        }
    }

    fn progress(&self) -> f32 {
        ((self.value.value - self.min) / (self.max - self.min).max(1e-4)).clamp(0.0, 1.0)
    }

    fn target_value(&self) -> f32 {
        self.value.target
    }

    fn press(&mut self) {
        self.pending_release = false;
        self.press_progress.set_target(1.0);
        self.scale_x.set_target(self.pressed_scale);
        self.scale_y.set_target(self.pressed_scale);
    }

    fn release(&mut self) {
        self.pending_release = true;
        self.drag_velocity.set_target(0.0);
    }

    fn update_value(&mut self, target: f32) {
        self.value.set_target(target.clamp(self.min, self.max));
    }

    fn animate_to(&mut self, target: f32) {
        self.press();
        self.update_value(target);
        self.release();
    }

    fn push_drag_velocity(&mut self, normalized_delta: f32, dt: f32) {
        if dt > 1e-4 {
            let v = (normalized_delta / dt).clamp(-20.0, 20.0);
            self.drag_velocity.set_target(v);
        }
    }

    fn step(&mut self, dt: f32) -> bool {
        let mut active = false;
        active |= self.value.step(dt);
        active |= self.drag_velocity.step(dt);

        if self.pending_release {
            let threshold = (self.max - self.min).abs() * 0.025;
            if (self.value.value - self.value.target).abs() <= threshold {
                self.pending_release = false;
                self.press_progress.set_target(0.0);
                self.scale_x.set_target(1.0);
                self.scale_y.set_target(1.0);
            } else {
                active = true;
            }
        }

        active |= self.press_progress.step(dt);
        active |= self.scale_x.step(dt);
        active |= self.scale_y.step(dt);
        active
    }

    /// Computes final `(scale_x, scale_y)` with velocity-based liquid squash and stretch.
    fn effective_scale(&self, velocity_divisor: f32) -> (f32, f32) {
        let v = self.drag_velocity.value / velocity_divisor;
        let sx = self.scale_x.value / (1.0 - (v * 0.75).clamp(-0.2, 0.2));
        let sy = self.scale_y.value * (1.0 - (v * 0.25).clamp(-0.2, 0.2));
        (sx, sy)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveControl {
    Lens,
    ToggleGlass,
    ToggleDispersion,
    SliderBlur,
    SliderRefraction,
    SliderDispersion,
}

struct LiquidToggleState {
    selected: bool,
    drag: DampedDragState,
    did_drag: bool,
    last_x: f32,
    fraction: f32,
}

impl LiquidToggleState {
    fn new(selected: bool) -> Self {
        let initial = if selected { 1.0 } else { 0.0 };
        Self {
            selected,
            drag: DampedDragState::new(initial, 0.0, 1.0),
            did_drag: false,
            last_x: 0.0,
            fraction: initial,
        }
    }

    fn on_down(&mut self, x: f32) {
        self.did_drag = false;
        self.last_x = x;
        self.fraction = if self.selected { 1.0 } else { 0.0 };
        self.drag.press();
    }

    fn on_move(&mut self, x: f32, dt: f32) {
        let dx = x - self.last_x;
        self.last_x = x;
        if dx.abs() > 0.5 {
            self.did_drag = true;
        }
        let drag_width = 20.0;
        let delta = dx / drag_width;
        self.fraction = (self.fraction + delta).clamp(0.0, 1.0);
        self.drag.update_value(self.fraction);
        self.drag.push_drag_velocity(delta, dt);
    }

    fn on_up(&mut self) -> bool {
        if self.did_drag {
            self.selected = self.drag.target_value() >= 0.5;
        } else {
            self.selected = !self.selected;
        }
        let target = if self.selected { 1.0 } else { 0.0 };
        self.fraction = target;
        self.drag.update_value(target);
        self.drag.release();
        self.did_drag = false;
        self.selected
    }

    fn set_selected(&mut self, selected: bool) {
        if self.selected != selected {
            self.selected = selected;
            let target = if selected { 1.0 } else { 0.0 };
            self.fraction = target;
            self.drag.animate_to(target);
        }
    }
}

struct LiquidSliderState {
    drag: DampedDragState,
    track_width: f32,
    last_x: f32,
}

impl LiquidSliderState {
    fn new(initial: f32, min: f32, max: f32, track_width: f32) -> Self {
        Self {
            drag: DampedDragState::new(initial, min, max),
            track_width,
            last_x: 0.0,
        }
    }

    fn value(&self) -> f32 {
        self.drag.target_value()
    }

    fn on_down(&mut self, x: f32) {
        self.last_x = x;
        self.drag.press();
    }

    fn on_move(&mut self, x: f32, dt: f32) -> f32 {
        let dx = x - self.last_x;
        self.last_x = x;
        let norm_delta = dx / self.track_width;
        let span = self.drag.max - self.drag.min;
        let next =
            (self.drag.target_value() + span * norm_delta).clamp(self.drag.min, self.drag.max);
        self.drag.update_value(next);
        self.drag.push_drag_velocity(norm_delta, dt);
        next
    }

    fn on_up(&mut self) {
        self.drag.release();
    }

    fn set_value(&mut self, val: f32) {
        self.drag.animate_to(val);
    }
}

struct LiquidGlassPlayground {
    lens_pos: Point<Pixels>,
    lens_drag_offset: Point<Pixels>,
    active: Option<ActiveControl>,
    last_frame: Instant,
    toggle_glass: LiquidToggleState,
    toggle_dispersion: LiquidToggleState,
    slider_blur: LiquidSliderState,
    slider_refraction: LiquidSliderState,
    slider_dispersion: LiquidSliderState,
    corner_radius: f32,
    corner_smoothing: f32,
}

impl LiquidGlassPlayground {
    fn new() -> Self {
        Self {
            lens_pos: point(px(360.), px(110.)),
            lens_drag_offset: point(px(0.), px(0.)),
            active: None,
            last_frame: Instant::now(),
            toggle_glass: LiquidToggleState::new(true),
            toggle_dispersion: LiquidToggleState::new(true),
            slider_blur: LiquidSliderState::new(2.0, 0.0, 24.0, 210.0),
            slider_refraction: LiquidSliderState::new(48.0, 0.0, 96.0, 210.0),
            slider_dispersion: LiquidSliderState::new(0.7, 0.0, 1.5, 210.0),
            corner_radius: 56.0,
            corner_smoothing: 0.8,
        }
    }

    fn step_animations(&mut self, window: &mut Window) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;

        let mut animating = false;
        animating |= self.toggle_glass.drag.step(dt);
        animating |= self.toggle_dispersion.drag.step(dt);
        animating |= self.slider_blur.drag.step(dt);
        animating |= self.slider_refraction.drag.step(dt);
        animating |= self.slider_dispersion.drag.step(dt);

        if animating {
            window.request_animation_frame();
        }
    }

    fn current_glass(&self) -> Option<LiquidGlass> {
        self.toggle_glass.selected.then(|| {
            let amount = self.slider_refraction.drag.value.value;
            let dispersion = if self.toggle_dispersion.selected {
                self.slider_dispersion.drag.value.value
            } else {
                0.0
            };
            LiquidGlass::default()
                .refraction_height(px((amount * 0.5).max(8.0)))
                .refraction_amount(px(amount))
                .zoom(1.0)
                .chromatic_aberration(dispersion)
                .vibrancy(1.5)
                .highlight_intensity(0.6)
                .highlight_width(px(1.5))
        })
    }

    /// Port of AndroidLiquidGlass's `LiquidToggle`.
    fn render_liquid_toggle(
        &self,
        label: &'static str,
        state: &LiquidToggleState,
        control: ActiveControl,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let progress = state.drag.progress();
        let press = state.drag.press_progress.value;
        let (sx, sy) = state.drag.effective_scale(14.0);

        let track_off = hsla(0.0, 0.0, 0.48, 0.38);
        let track_on = rgb(0x30d158).into();
        let track_color = lerp_hsla(track_off, track_on, progress);

        let base_w = 40.0;
        let base_h = 24.0;
        let w = base_w * sx;
        let h = base_h * sy;
        let center_x = lerp(2.0 + base_w * 0.5, 22.0 + base_w * 0.5, progress);
        let center_y = 14.0;

        let mut thumb = div()
            .absolute()
            .left(px(center_x - w * 0.5))
            .top(px(center_y - h * 0.5))
            .w(px(w))
            .h(px(h))
            .rounded_full()
            .bg(Hsla::white().opacity((1.0 - press).clamp(0.08, 1.0)))
            .shadow(vec![
                BoxShadow::new(px(0.), px(2.), hsla(0., 0., 0., 0.22)).blur_radius(px(6.)),
            ]);

        if press > 0.01 {
            let blur = 6.0 * (1.0 - press);
            if blur > 0.2 {
                thumb = thumb.backdrop_blur(px(blur));
            }
            thumb = thumb.liquid_glass(
                LiquidGlass::default()
                    .refraction_height(px(6.0 * press))
                    .refraction_amount(px(12.0 * press))
                    .zoom(lerp(1.0, 0.8, press))
                    .chromatic_aberration(0.5 * press)
                    .vibrancy(1.45)
                    .highlight_intensity(0.9 * press)
                    .highlight_width(px(1.5)),
            );
        }

        div()
            .flex()
            .items_center()
            .gap_3()
            .child(
                div()
                    .text_xs()
                    .text_color(Hsla::white().opacity(0.9))
                    .child(label),
            )
            .child(
                div()
                    .relative()
                    .w(px(64.))
                    .h(px(28.))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                            this.active = Some(control);
                            match control {
                                ActiveControl::ToggleGlass => {
                                    this.toggle_glass.on_down(f32::from(event.position.x))
                                }
                                ActiveControl::ToggleDispersion => {
                                    this.toggle_dispersion.on_down(f32::from(event.position.x))
                                }
                                _ => {}
                            }
                            this.last_frame = Instant::now();
                            cx.notify();
                        }),
                    )
                    // Track pill
                    .child(div().size_full().rounded_full().bg(track_color))
                    // Liquid glass thumb
                    .child(thumb),
            )
    }

    /// Port of AndroidLiquidGlass's `LiquidSlider`.
    fn render_liquid_slider(
        &self,
        label: &'static str,
        value_text: String,
        state: &LiquidSliderState,
        control: ActiveControl,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let progress = state.drag.progress();
        let press = state.drag.press_progress.value;
        let (sx, sy) = state.drag.effective_scale(10.0);

        let track_w = state.track_width;
        let base_w = 40.0;
        let base_h = 24.0;
        let w = base_w * sx;
        let h = base_h * sy;
        let thumb_center_x = (track_w * progress).clamp(base_w * 0.25, track_w - base_w * 0.25);
        let center_y = 14.0;

        let mut thumb = div()
            .absolute()
            .left(px(thumb_center_x - w * 0.5))
            .top(px(center_y - h * 0.5))
            .w(px(w))
            .h(px(h))
            .rounded_full()
            .bg(Hsla::white().opacity((1.0 - press).clamp(0.08, 1.0)))
            .shadow(vec![
                BoxShadow::new(px(0.), px(2.), hsla(0., 0., 0., 0.25)).blur_radius(px(6.)),
            ]);

        if press > 0.01 {
            let blur = 6.0 * (1.0 - press);
            if blur > 0.2 {
                thumb = thumb.backdrop_blur(px(blur));
            }
            thumb = thumb.liquid_glass(
                LiquidGlass::default()
                    .refraction_height(px(10.0 * press))
                    .refraction_amount(px(14.0 * press))
                    .zoom(lerp(1.0, 1.08, press))
                    .chromatic_aberration(-0.4 * press)
                    .vibrancy(1.5)
                    .highlight_intensity(0.9 * press)
                    .highlight_width(px(1.5)),
            );
        }

        div()
            .flex()
            .items_center()
            .gap_3()
            .child(
                div()
                    .w(px(74.))
                    .text_xs()
                    .text_color(Hsla::white().opacity(0.9))
                    .child(label),
            )
            .child(
                div()
                    .relative()
                    .w(px(track_w))
                    .h(px(28.))
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                            this.active = Some(control);
                            match control {
                                ActiveControl::SliderBlur => {
                                    this.slider_blur.on_down(f32::from(event.position.x))
                                }
                                ActiveControl::SliderRefraction => {
                                    this.slider_refraction.on_down(f32::from(event.position.x))
                                }
                                ActiveControl::SliderDispersion => {
                                    this.slider_dispersion.on_down(f32::from(event.position.x))
                                }
                                _ => {}
                            }
                            this.last_frame = Instant::now();
                            cx.notify();
                        }),
                    )
                    // Track background
                    .child(
                        div()
                            .relative()
                            .w_full()
                            .h(px(6.))
                            .rounded_full()
                            .bg(hsla(0.0, 0.0, 0.55, 0.35))
                            .child(
                                div()
                                    .h_full()
                                    .w(px((track_w * progress).max(0.0)))
                                    .rounded_full()
                                    .bg(rgb(0x0091ff)),
                            ),
                    )
                    // Liquid glass thumb
                    .child(thumb),
            )
            .child(
                div()
                    .w(px(36.))
                    .text_right()
                    .text_xs()
                    .text_color(Hsla::white().opacity(0.85))
                    .child(SharedString::from(value_text)),
            )
    }

    fn render_preset(
        &self,
        label: &'static str,
        on_click: impl Fn(&mut Self) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .px_3()
            .py_1()
            .rounded_full()
            .bg(Hsla::white().opacity(0.18))
            .hover(|s| s.bg(Hsla::white().opacity(0.32)))
            .border_1()
            .border_color(Hsla::white().opacity(0.25))
            .cursor_pointer()
            .text_xs()
            .text_color(Hsla::white())
            .child(label)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    on_click(this);
                    this.last_frame = Instant::now();
                    cx.notify();
                }),
            )
    }
}

impl Render for LiquidGlassPlayground {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.step_animations(window);

        let glass = self.current_glass();
        let blur = self.slider_blur.drag.value.value;

        let mut lens = div()
            .absolute()
            .left(self.lens_pos.x)
            .top(self.lens_pos.y)
            .w(px(280.))
            .h(px(190.))
            .rounded(px(self.corner_radius))
            .corner_smoothing(self.corner_smoothing)
            .cursor_grab()
            .bg(Hsla::white().opacity(0.06))
            .shadow(vec![
                BoxShadow::new(px(0.), px(16.), hsla(0., 0., 0., 0.35)).blur_radius(px(32.)),
            ])
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap_1()
            .child(
                div()
                    .text_lg()
                    .text_color(Hsla::white().opacity(0.95))
                    .child("Liquid Glass"),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(Hsla::white().opacity(0.75))
                    .child("Drag lens or try controls below"),
            )
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, _| {
                    this.active = Some(ActiveControl::Lens);
                    this.lens_drag_offset = point(
                        event.position.x - this.lens_pos.x,
                        event.position.y - this.lens_pos.y,
                    );
                }),
            );

        if blur > 0.1 {
            lens = lens.backdrop_blur(px(blur));
        }
        if let Some(glass) = glass {
            lens = lens.liquid_glass(glass);
        }

        div()
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(linear_gradient(
                135.,
                linear_color_stop(rgb(0x0f172a), 0.),
                linear_color_stop(rgb(0x312e81), 1.),
            ))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                let Some(active) = this.active else {
                    return;
                };
                let dt = (Instant::now() - this.last_frame)
                    .as_secs_f32()
                    .max(1.0 / 120.0);
                match active {
                    ActiveControl::Lens => {
                        this.lens_pos = point(
                            event.position.x - this.lens_drag_offset.x,
                            event.position.y - this.lens_drag_offset.y,
                        );
                    }
                    ActiveControl::ToggleGlass => {
                        this.toggle_glass.on_move(f32::from(event.position.x), dt);
                    }
                    ActiveControl::ToggleDispersion => {
                        this.toggle_dispersion.on_move(f32::from(event.position.x), dt);
                    }
                    ActiveControl::SliderBlur => {
                        this.slider_blur.on_move(f32::from(event.position.x), dt);
                    }
                    ActiveControl::SliderRefraction => {
                        this.slider_refraction.on_move(f32::from(event.position.x), dt);
                    }
                    ActiveControl::SliderDispersion => {
                        this.slider_dispersion.on_move(f32::from(event.position.x), dt);
                    }
                }
                cx.notify();
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if let Some(active) = this.active.take() {
                        match active {
                            ActiveControl::ToggleGlass => {
                                this.toggle_glass.on_up();
                            }
                            ActiveControl::ToggleDispersion => {
                                this.toggle_dispersion.on_up();
                            }
                            ActiveControl::SliderBlur => this.slider_blur.on_up(),
                            ActiveControl::SliderRefraction => this.slider_refraction.on_up(),
                            ActiveControl::SliderDispersion => this.slider_dispersion.on_up(),
                            ActiveControl::Lens => {}
                        }
                        this.last_frame = Instant::now();
                        cx.notify();
                    }
                }),
            )
            // Rich background content
            .child(
                div()
                    .size_full()
                    .p_8()
                    .pb(px(230.))
                    .flex()
                    .flex_col()
                    .gap_5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_2xl()
                                    .text_color(Hsla::white())
                                    .child("GPUI Windows — Liquid Glass + Controls"),
                            )
                            .child(
                                div()
                                    .px_3()
                                    .py_1()
                                    .rounded_full()
                                    .bg(rgb(0xec4899))
                                    .text_sm()
                                    .text_color(Hsla::white())
                                    .child("DirectX 11 HLSL"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_6()
                            .child(
                                div()
                                    .flex_1()
                                    .h(px(160.))
                                    .rounded(px(24.))
                                    .p_6()
                                    .bg(linear_gradient(
                                        45.,
                                        linear_color_stop(rgb(0xf97316), 0.),
                                        linear_color_stop(rgb(0xec4899), 1.),
                                    ))
                                    .flex()
                                    .flex_col()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xl()
                                            .text_color(Hsla::white())
                                            .child("Refraction & Dispersion"),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .text_color(Hsla::white().opacity(0.9))
                                            .child("Press & drag the Liquid Toggle or Liquid Sliders below to feel the damped spring jelly physics."),
                                    ),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .h(px(160.))
                                    .rounded(px(24.))
                                    .p_6()
                                    .bg(linear_gradient(
                                        45.,
                                        linear_color_stop(rgb(0x06b6d4), 0.),
                                        linear_color_stop(rgb(0x6366f1), 1.),
                                    ))
                                    .flex()
                                    .flex_col()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_xl()
                                            .text_color(Hsla::white())
                                            .child("7-Tap Spectral Split"),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .text_color(Hsla::white().opacity(0.9))
                                            .child("Bevel refraction, 7-tap triangular dispersion & key/fill rim highlight ported from 0kzh/glisse (MIT)."),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .rounded(px(24.))
                            .p_5()
                            .bg(pattern_slash(Hsla::white().opacity(0.28), 10., 16.))
                            .border_1()
                            .border_color(Hsla::white().opacity(0.2))
                            .flex()
                            .flex_wrap()
                            .gap_4()
                            .items_center()
                            .justify_around()
                            .children(
                                [
                                    (0xef4444u32, "RED"),
                                    (0xf59e0bu32, "AMBER"),
                                    (0x10b981u32, "EMERALD"),
                                    (0x3b82f6u32, "BLUE"),
                                    (0x8b5cf6u32, "VIOLET"),
                                    (0xf43f5eu32, "ROSE"),
                                ]
                                .map(|(hex, name)| {
                                    div()
                                        .w(px(130.))
                                        .h(px(80.))
                                        .rounded(px(18.))
                                        .bg(rgb(hex))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_sm()
                                        .text_color(Hsla::white())
                                        .child(name)
                                }),
                            ),
                    ),
            )
            // Floating Liquid Glass panel containing Presets, LiquidToggle, and LiquidSlider
            .child(
                div()
                    .absolute()
                    .left(px(32.))
                    .right(px(32.))
                    .bottom(px(20.))
                    .rounded(px(24.))
                    .corner_smoothing(0.8)
                    .backdrop_blur(px(10.))
                    .liquid_glass(
                        LiquidGlass::default()
                            .refraction_height(px(14.))
                            .refraction_amount(px(22.))
                            .chromatic_aberration(0.3)
                            .highlight_intensity(0.45),
                    )
                    .bg(Hsla::black().opacity(0.25))
                    .p_4()
                    .flex()
                    .flex_col()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(self.render_preset("Clear Glass", |s| {
                                        s.toggle_glass.set_selected(true);
                                        s.toggle_dispersion.set_selected(true);
                                        s.slider_blur.set_value(0.0);
                                        s.slider_refraction.set_value(48.0);
                                        s.slider_dispersion.set_value(0.6);
                                    }, cx))
                                    .child(self.render_preset("Frosted Glass", |s| {
                                        s.toggle_glass.set_selected(true);
                                        s.toggle_dispersion.set_selected(true);
                                        s.slider_blur.set_value(6.0);
                                        s.slider_refraction.set_value(36.0);
                                        s.slider_dispersion.set_value(0.3);
                                    }, cx))
                                    .child(self.render_preset("Crystal Lens", |s| {
                                        s.toggle_glass.set_selected(true);
                                        s.toggle_dispersion.set_selected(true);
                                        s.slider_blur.set_value(0.0);
                                        s.slider_refraction.set_value(72.0);
                                        s.slider_dispersion.set_value(1.0);
                                    }, cx))
                                    .child(self.render_preset("Plain Blur", |s| {
                                        s.toggle_glass.set_selected(false);
                                        s.slider_blur.set_value(12.0);
                                    }, cx)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_6()
                                    .child(self.render_liquid_toggle(
                                        "Liquid Glass",
                                        &self.toggle_glass,
                                        ActiveControl::ToggleGlass,
                                        cx,
                                    ))
                                    .child(self.render_liquid_toggle(
                                        "Dispersion",
                                        &self.toggle_dispersion,
                                        ActiveControl::ToggleDispersion,
                                        cx,
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap_4()
                            .child(self.render_liquid_slider(
                                "Blur",
                                format!("{:.0}px", self.slider_blur.value()),
                                &self.slider_blur,
                                ActiveControl::SliderBlur,
                                cx,
                            ))
                            .child(self.render_liquid_slider(
                                "Refraction",
                                format!("{:.0}px", self.slider_refraction.value()),
                                &self.slider_refraction,
                                ActiveControl::SliderRefraction,
                                cx,
                            ))
                            .child(self.render_liquid_slider(
                                "Dispersion",
                                format!("{:.2}", self.slider_dispersion.value()),
                                &self.slider_dispersion,
                                ActiveControl::SliderDispersion,
                                cx,
                            )),
                    ),
            )
            // Draggable Liquid Glass lens (rendered last so it always floats above the control bar)
            .child(lens)
    }
}

fn main() {
    application().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1140.), px(760.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| cx.new(|_| LiquidGlassPlayground::new()),
        )
        .unwrap();
        cx.activate(true);
    });
}
