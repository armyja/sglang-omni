//go:build voxt_amd

package models

// Keep the 1.7B speed-up model and its normal installed-only default.
// The smaller alternative is not supported by the Radeon worker.
func init() {
	for i := range catalog {
		if catalog[i].ID == ASRAccurate {
			catalog[i].Alternatives = nil
		}
	}
}
