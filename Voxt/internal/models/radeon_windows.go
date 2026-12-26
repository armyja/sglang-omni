//go:build voxt_amd

package models

// This build uses the 1.7B snapshot with the standard decoder. Leave the
// shared cache and other applications' ownership of downloaded drafts intact.
func init() {
	for i := range catalog {
		if catalog[i].ID == ASRAccurate {
			catalog[i].Draft = ""
			catalog[i].Alternatives = nil
		}
	}
}
