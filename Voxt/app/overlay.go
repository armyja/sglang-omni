package main

// The session overlay's view and its UI-local state. Native window lifetime,
// session projection, measurement ownership, and actions live in session files.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/markdown"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// overlayMode is what the overlay shows.
type overlayMode string

const (
	ovHidden    overlayMode = ""
	ovRecording overlayMode = "recording"
	ovWorking   overlayMode = "working"
	ovNotice    overlayMode = "notice"
	ovAnswer    overlayMode = "answer"
)

func (mode overlayMode) String() string {
	if mode == ovHidden {
		return "hidden"
	}
	return string(mode)
}

// sessionOverlayLocalUI owns widget state that is not part of the session DTO.
type sessionOverlayLocalUI struct {
	lines         linesScroll
	growth        recordingGrowth
	cardScroll    ui.ScrollState
	cardScrollKey string
	// cardThumbKey is the body and text that asked for a frame to place its thumb in.
	cardThumbKey string
	cardThumbs   []*ui.Bitmap
	cardPreviews []answerInputPreview
	bubbleCopied string
	cardResizing bool // a resize handle of the answer card is held
	bubbleSeq    int
	langScroll   ui.ScrollState
	// mdCard and mdBubble are how the card's and its bubbles' Markdown
	// renders (overlay_card_markdown.go).
	mdCard, mdBubble markdown.Options
}

type sessionOverlayLocal struct {
	Overlay *sessionOverlayLocalUI
	Card    *answerCardUI
}

type sessionOverlayLayout struct {
	Width, Height int
	Radius, Alpha float32
	Palette       string
	ReadingFont   string
	DarkFace      bool // note (luojiaxuan): settings.Overlay.Dark
	ShowTime      bool
	LiveLines     bool
	AlignLeft     bool // settings.Overlay.Align
	Top           bool
	Reveal        bool
	Measured      map[ovSized]ovMeasured
	Exact         bool
	LiveID        string
	LiveWidth     int
	LiveHeight    int
	StreamHeight  float32
	// CardScrolls is whether the answer card's body is as high as the
	// screen's room lets it be: below that the card grows to its text,
	// and the body does not scroll.
	CardScrolls bool
}

// sessionOverlayAnimation is what moves in a frame: Phase seconds in, and
// the waveform's bars at a time as they glide (Wave; nil: straight from
// the levels), which its drawing asks for at every frame it paints.
type sessionOverlayAnimation struct {
	Motion bool
	Phase  float64
	Wave   func(time.Time) layout.Wave
}

type sessionOverlayMeasurement struct {
	Key           ovSized
	Width, Height float32
}

func sessionOverlayContent(
	state func() *sessionOverlayViewState,
	layoutState func() sessionOverlayLayout,
	actions sessionOverlayActions,
	local sessionOverlayLocal,
	animation func() sessionOverlayAnimation,
	onMeasured func([]sessionOverlayMeasurement),
	onReveal func(),
) func(*ui.Context) {
	return func(context *ui.Context) {
		sessionOverlayView(context, state(), layoutState(), actions, local, animation(), onMeasured, onReveal)
	}
}

func sessionOverlayView(
	context *ui.Context,
	state *sessionOverlayViewState,
	layoutState sessionOverlayLayout,
	actions sessionOverlayActions,
	local sessionOverlayLocal,
	animation sessionOverlayAnimation,
	onMeasured func([]sessionOverlayMeasurement),
	onReveal func(),
) {
	context.SetTheme(overlayTheme(layoutState.Palette, layoutState.DarkFace))
	defer context.Root().Background(ui.Transparent)
	sessionOverlayMeasure(context, state, layoutState, onMeasured)
	if layoutState.Reveal && onReveal != nil {
		onReveal()
	}
	if !animation.Motion {
		context.DisableAnimations()
	}
	switch {
	case animation.Motion && (state.Mode == ovRecording || state.Mode == ovWorking || state.Mode == ovAnswer && state.Card != nil && (state.Card.Recording || state.Card.Busy && !state.Card.Conversation)):
		context.After(layout.Tick)
	case state.Mode == ovRecording && layoutState.ShowTime:
		context.After(250 * time.Millisecond)
	}
	look := pillLook{time: layoutState.ShowTime, lines: layoutState.LiveLines, left: layoutState.AlignLeft, font: layoutState.ReadingFont, scroll: &local.Overlay.lines,
		motion: animation.Motion, phase: animation.Phase, wave: animation.Wave, w: layoutState.Width}
	root := ui.Column(context).Fill().Padding(layout.Pad)
	if !layoutState.Top && layoutState.LiveLines && (state.Mode == ovRecording || state.Mode == ovWorking) {
		root.Justify(ui.End)
	}
	root.Children(func() {
		switch state.Mode {
		case ovAnswer:
			face := faceStyle(context, ui.Column(context.Key("ov-face")), layoutState.Radius, layoutState.Alpha).Children(func() {
				overlayCard(context, state, layoutState, actions, local, animation, onMeasured)
			})
			actions.cardHovered(face.Hovered())
		case ovNotice:
			overlayNotice(context, state.Notice, layoutState.Radius, layoutState.Alpha, actions)
		default:
			face := faceStyle(context, ui.Column(context.Key("ov-face")), layoutState.Radius, layoutState.Alpha).DragWindow()
			if layoutState.LiveLines {
				// The native window is already at its final size. Grow the
				// visible surface inside it, anchored at the configured edge.
				height := local.Overlay.growth.step(context.Now(), state.SessionID, layoutState.Height, animation.Motion)
				if height < float32(layoutState.Height) {
					face.Height(height).Clip()
					context.After(16 * time.Millisecond)
				}
			}
			face.Children(func() {
				overlayPill(context, state, look, actions)
			})
		}
	})
}

// Adapted from upstream sheetFace.step (#6135) for this fixed-width bar.
type recordingGrowth struct {
	session              string
	start                time.Time
	from, height, target float32
}

var recordingEase = ui.CubicBezier(0.22, 1, 0.36, 1)

func (g *recordingGrowth) step(now time.Time, session string, height int, motion bool) float32 {
	const duration = 240 * time.Millisecond
	target := float32(height)
	switch {
	case !motion || g.session != session || g.height == 0 || target <= g.height:
		*g = recordingGrowth{session: session, height: target, target: target}
		return target
	case g.target != target:
		g.start, g.from, g.target = now, g.height, target
	}
	u := min(1, max(0, float32(now.Sub(g.start))/float32(duration)))
	g.height = g.from + (target-g.from)*recordingEase(u)
	return g.height
}

// note (luojiaxuan): overlayTheme is the HUD's theme: the light one in Voxt's blue
// (overlayBlue, as it is: a palette's accent is toned down for text on
// white), or with dark (settings.Overlay.Dark) the dark variant of palette.
func overlayTheme(palette string, dark bool) *ui.Theme {
	if !dark {
		theme := *ui.LightTheme()
		styleThemeTokens(&theme, overlayLightTokens)
		return &theme
	}
	theme := *ui.DarkTheme()
	styleTheme(&theme, palette)
	return &theme
}

// note (luojiaxuan): overlayBlue is the light face's accent.
const overlayBlue = "#0a78f2"

var overlayLightTokens = makeTokens(false, paletteColors{accent: ui.Hex(overlayBlue), background: lightGreys[0]})
