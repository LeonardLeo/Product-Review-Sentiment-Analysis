"""Exercise the generated report on desktop and mobile without network access."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

def check():
    root=Path("results").resolve()
    metrics=json.loads((root/"metrics.json").read_text())
    triage=metrics["results"][metrics["selected"]]["complaint_triage"]
    with sync_playwright() as p:
        browser=p.chromium.launch()
        for name,viewport in [("desktop",{"width":1366,"height":900}),("mobile",{"width":390,"height":844})]:
            page=browser.new_page(viewport=viewport,device_scale_factor=1)
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.route("http**/*",lambda route:route.abort())
            page.goto((root/"report.html").as_uri())
            assert page.locator("#overview-stats .stat").count()==4
            for tab in ("overview","triage","cohorts","method"):
                page.locator(f'[data-tab="{tab}"]').click()
                assert page.locator(f"#{tab}").is_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (name,tab)
                if tab=="cohorts" and name=="mobile":
                    assert page.locator(".cohort-table").evaluate("(t) => t.scrollWidth <= t.clientWidth + 1")
                    assert not page.locator("#cohort-counts").evaluate("(el) => el.open")
                    page.locator("#cohort-counts summary").click()
                    assert page.locator("#lengths td[data-label=Recall]").first.is_visible()
                    assert page.locator("#lengths td[data-label=Recall]").count()==len(triage["review_length"])
                    page.locator("#cohort-counts summary").click()
                if tab=="overview":
                    assert page.locator(".axis div").evaluate("(el) => Math.abs(el.getBoundingClientRect().left - document.querySelector(\".dot-track\").getBoundingClientRect().left) < 2")
                if tab=="triage":
                    assert page.locator("#tradeoff path").count()==3
                    assert page.locator("#tradeoff circle").count()==3
                    for button,key in [("default","default"),("tuned","training_selected")]:
                        page.locator("#"+button).click()
                        expected=triage[key]["point"]
                        assert page.locator("#threshold-value").inner_text()==f'{expected["threshold"]:.3f}'
                        assert page.locator("#triage-stats strong").first.inner_text()==f'{expected["flagged"]:,}'
                    page.locator("#threshold").focus()
                    page.keyboard.press("End")
                    assert page.locator("#threshold-value").inner_text()=="1.000"
                    assert page.locator("#triage-stats strong").first.inner_text()=="0"
                    assert page.locator("#tradeoff circle").count()==2
                    assert page.locator("#bars").inner_text().find("—")>=0
                    page.locator("#tuned").click()
                page.screenshot(path=str(root/f"report_{name}_{tab}.png"),full_page=True)
            assert not errors, errors
            page.close()
        browser.close()
    print("Desktop and mobile report checks passed")
if __name__=="__main__":
    check()
