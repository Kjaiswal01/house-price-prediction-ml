document.addEventListener('DOMContentLoaded', () => {
  const benchmarks = [
    { name: 'Panvel', price: 62.81 },
    { name: 'Kharghar', price: 86.09 },
    { name: 'CBD Belapur', price: 99.17 },
    { name: 'Thane West', price: 113.89 },
    { name: 'Nerul', price: 116.24 },
    { name: 'Vashi', price: 131.83 },
    { name: 'Andheri West', price: 203.86 }
  ];

  const historyItems = [];

  function renderBenchmarks(selectedLocality) {
    const container = document.getElementById('benchmarkBars');
    const maxPrice = 210;
    container.innerHTML = benchmarks.map(item => {
      const pct = Math.round((item.price / maxPrice) * 100);
      const isSelected = item.name === selectedLocality;
      return `
        <div class="bench-row">
          <span style="color: ${isSelected ? '#6ee7b7' : '#cbd5e1'}; font-weight: ${isSelected ? '700' : '400'};">${item.name}</span>
          <div class="bench-track">
            <div class="bench-fill ${isSelected ? 'active' : ''}" style="width: ${pct}%;"></div>
          </div>
          <span class="bench-val">₹${item.price.toFixed(0)}L</span>
        </div>
      `;
    }).join('');
  }

  function calculateMonthlyEMI(priceLakhs) {
    const loanPrincipal = priceLakhs * 100000 * 0.80; // 80% LTV
    const monthlyRate = 0.085 / 12; // 8.5% annual interest
    const months = 20 * 12; // 20 years
    const emi = (loanPrincipal * monthlyRate * Math.pow(1 + monthlyRate, months)) / (Math.pow(1 + monthlyRate, months) - 1);
    return Math.round(emi);
  }

  function renderHistory() {
    const list = document.getElementById('historyList');
    if (historyItems.length === 0) return;
    list.innerHTML = historyItems.slice(0, 4).map(h => `
      <div class="history-item">
        <span>${h.bhk} BHK • ${h.locality} (${h.area} sq.ft)</span>
        <strong>₹ ${h.price.toFixed(2)} L</strong>
      </div>
    `).join('');
  }

  renderBenchmarks('Kharghar');

  const areaSlider = document.getElementById('areaSlider');
  const areaInput = document.getElementById('carpet_area_sqft');
  const areaBadge = document.getElementById('areaBadge');

  areaSlider.addEventListener('input', () => {
    areaInput.value = areaSlider.value;
    areaBadge.textContent = `${areaSlider.value} sq. ft.`;
  });

  areaInput.addEventListener('input', () => {
    const clamped = Math.min(2500, Math.max(320, Number(areaInput.value) || 320));
    areaSlider.value = clamped;
    areaBadge.textContent = `${clamped} sq. ft.`;
  });

  document.getElementById('bhk').addEventListener('change', (e) => {
    const bhkVal = Number(e.target.value);
    const areaByBhk = { 1: 480, 2: 780, 3: 1150, 4: 1600 };
    const bathsByBhk = { 1: 1, 2: 2, 3: 3, 4: 4 };
    const suggestedArea = areaByBhk[bhkVal] || 780;
    areaInput.value = suggestedArea;
    areaSlider.value = suggestedArea;
    areaBadge.textContent = `${suggestedArea} sq. ft.`;
    document.getElementById('bathrooms').value = bathsByBhk[bhkVal] || 2;
  });

  const presets = {
    kharghar2bhk: { locality: 'Kharghar', bhk: 2, carpet_area_sqft: 780, bathrooms: 2, floor_num: 8, age_years: 4, parking: 1, furnishing: 'Semi-Furnished' },
    panvel1bhk:   { locality: 'Panvel', bhk: 1, carpet_area_sqft: 500, bathrooms: 1, floor_num: 5, age_years: 2, parking: 1, furnishing: 'Unfurnished' },
    vashi3bhk:    { locality: 'Vashi', bhk: 3, carpet_area_sqft: 1150, bathrooms: 3, floor_num: 12, age_years: 7, parking: 2, furnishing: 'Furnished' },
    andheri3bhk:  { locality: 'Andheri West', bhk: 3, carpet_area_sqft: 1200, bathrooms: 3, floor_num: 15, age_years: 5, parking: 2, furnishing: 'Furnished' }
  };

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = presets[btn.dataset.preset];
      if (!p) return;
      document.getElementById('locality').value = p.locality;
      document.getElementById('bhk').value = p.bhk;
      areaInput.value = p.carpet_area_sqft;
      areaSlider.value = p.carpet_area_sqft;
      areaBadge.textContent = `${p.carpet_area_sqft} sq. ft.`;
      document.getElementById('bathrooms').value = p.bathrooms;
      document.getElementById('floor_num').value = p.floor_num;
      document.getElementById('age_years').value = p.age_years;
      document.getElementById('parking').value = p.parking;
      document.getElementById('furnishing').value = p.furnishing;
      document.getElementById('predictForm').requestSubmit();
    });
  });

  document.getElementById('predictForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const submitBtn = document.getElementById('submitBtn');
    const errorBanner = document.getElementById('errorBanner');
    errorBanner.style.display = 'none';

    const payload = {
      locality: document.getElementById('locality').value,
      bhk: Number(document.getElementById('bhk').value),
      carpet_area_sqft: Number(areaInput.value),
      bathrooms: Number(document.getElementById('bathrooms').value),
      floor_num: Number(document.getElementById('floor_num').value),
      age_years: Number(document.getElementById('age_years').value),
      parking: Number(document.getElementById('parking').value),
      furnishing: document.getElementById('furnishing').value
    };

    submitBtn.disabled = true;
    submitBtn.textContent = 'Generating Valuation...';

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Prediction failed');

      const lakhs = result.predicted_price_lakhs;
      const lowRange = Math.max(20, lakhs - 9.27).toFixed(2);
      const highRange = (lakhs + 9.27).toFixed(2);
      const rate = Math.round((lakhs * 100000) / payload.carpet_area_sqft);
      const emi = calculateMonthlyEMI(lakhs);

      document.getElementById('summaryLabel').textContent =
        `${payload.bhk} BHK in ${payload.locality} • ${payload.carpet_area_sqft} sq. ft. • ${payload.furnishing}`;
      document.getElementById('priceLakhs').textContent = `₹ ${lakhs.toFixed(2)} Lakhs`;
      document.getElementById('priceRange').textContent = `Fair Market Range: ₹ ${lowRange}L – ₹ ${highRange}L`;
      document.getElementById('ratePerSqft').textContent = `₹ ${rate.toLocaleString('en-IN')}`;
      document.getElementById('emiEstimate').textContent = `₹ ${emi.toLocaleString('en-IN')} / mo`;

      historyItems.unshift({ bhk: payload.bhk, locality: payload.locality, area: payload.carpet_area_sqft, price: lakhs });
      renderHistory();
      renderBenchmarks(payload.locality);
    } catch (err) {
      errorBanner.textContent = err.message;
      errorBanner.style.display = 'block';
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = 'Generate Instant Valuation';
    }
  });
});
