import { input } from "./ui.jsx";

// Nama yang ditampilkan untuk setiap model dari backend.
export const NAMA_MODEL = {
  gabungan: "Gabungan (ResNet50 + VGG16)",
  resnet50: "ResNet50",
  vgg16: "VGG16",
};

// Dropdown untuk memilih model yang dipakai (model yang ada di pengaturan.model_tersedia).
export default function PilihModel({ daftar, nilai, onUbah, disabled = false }) {
  return (
    <label className="block space-y-2 text-sm">
      <span className="font-semibold text-ink">Model</span>
      <select
        value={nilai ?? ""}
        onChange={(e) => onUbah(e.target.value)}
        disabled={disabled || daftar.length === 0}
        className={input}
      >
        {daftar.map((nama) => (
          <option key={nama} value={nama}>
            {NAMA_MODEL[nama] ?? nama}
          </option>
        ))}
      </select>
    </label>
  );
}
