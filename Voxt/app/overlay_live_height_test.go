package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// The first draw reports the actual height. An estimate for the next
// partial must never move the window away from that height and back.
func TestLiveLinesHoldMeasuredHeight(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.measureHook = nil
	a.prefs.Overlay.LiveLines = true
	a.sess = session.Snapshot{ID: "first", State: session.Recording}
	draw := func(text string) {
		a.sess.Partial = text
		a.overlaySync()
		tt := hudTester(a.overlayView, a.ov.frame.Width, a.ov.frame.Height)
		frames(tt)
	}
	draw("中文")
	one := a.ov.frame
	a.sess.Partial = strings.Repeat("中文转录", 18)
	a.overlaySync()
	if a.ov.frame != one {
		t.Errorf("resized on estimate: %v -> %v", one, a.ov.frame)
	}
	draw(a.sess.Partial)
	two := a.ov.frame
	if two.Height <= one.Height || two.Y+two.Height != one.Y+one.Height {
		t.Fatalf("growth %v -> %v", one, two)
	}
	draw("中文转录")
	if a.ov.frame != two {
		t.Errorf("revised tail shrank the window: %v -> %v", two, a.ov.frame)
	}
	a.sess.ID = "second"
	draw("中文")
	if a.ov.frame != one {
		t.Errorf("new session inherited previous height: %v", a.ov.frame)
	}
}

func TestLiveLinesSecondWindowMeasuresItsOwnText(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.measureHook = nil
	a.prefs.Overlay.LiveLines = true
	a.sess = session.Snapshot{ID: "alongside-card", State: session.Recording, Partial: "中文转录"}
	a.refreshPillOverlay(time.Now(), ovRecording)
	key := liveLinesKey(a.sess.Partial, a.currentPillOverlayLayout().ReadingFont)
	a.postPillOverlayMeasurements([]sessionOverlayMeasurement{{Key: key, Width: layout.LinesTextW, Height: layout.LineH * 2}})
	_, h, exact := a.pillOverlaySize(ovRecording)
	if !exact || h != layout.LinesHeight(2*layout.LineH) {
		t.Fatalf("pill ignored its measurement: height %d, exact %t", h, exact)
	}
	a.sess.Partial += "新"
	a.refreshPillOverlay(time.Now(), ovRecording)
	if _, next, known := a.pillOverlaySize(ovRecording); known || next != h {
		t.Fatalf("unmeasured partial resized the second window: %d to %d, exact %t", h, next, known)
	}
}

func TestLiveLinesGrowthAndReducedMotion(t *testing.T) {
	var g recordingGrowth
	now := time.Now()
	one, two, three := layout.LiveH, layout.LiveH+layout.LineH, layout.LiveH+2*layout.LineH
	g.step(now, "s", one, true)
	if h := g.step(now, "s", two, true); h != float32(one) {
		t.Fatalf("jump to %v", h)
	}
	mid := g.step(now.Add(40*time.Millisecond), "s", two, true)
	if mid <= float32(one) || mid >= float32(two) {
		t.Fatalf("missing intermediate height %v", mid)
	}
	if h := g.step(now.Add(40*time.Millisecond), "s", three, true); h != mid {
		t.Fatalf("new line jumped to %v from %v", h, mid)
	}
	if h := g.step(now.Add(280*time.Millisecond), "s", three, true); h != float32(three) {
		t.Fatalf("did not settle at %d: %v", three, h)
	}
	if h := g.step(now, "next", one, true); h != float32(one) {
		t.Fatalf("stale height %v", h)
	}
	if h := g.step(now, "next", two, false); h != float32(two) {
		t.Fatalf("animated with reduced motion: %v", h)
	}
}

func TestLiveTextOnlyTrimsProvisionalPunctuation(t *testing.T) {
	s := session.Snapshot{ID: "s", State: session.Recording, Partial: "温度是 3.5 度。"}
	if got := pillSessionFor(s, false, "", "").Partial; got != "温度是 3.5 度" {
		t.Fatalf("preview: %q", got)
	}
	s.State = session.Recognizing
	if got := pillSessionFor(s, false, "", "").Partial; got != s.Partial {
		t.Fatalf("changed after release: %q", got)
	}
}
