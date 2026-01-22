import os
import nibabel as nib # Biblioteca para ler imagens .nii/.nii.gz
import numpy as np
import matplotlib.pyplot as plt

# Directorias
directoria_imagens = r"C:\Users\anita\datasets\Task05_Prostate"
print(f"Directoria de imagens originais: {directoria_imagens}\n")

pasta_segmentacao_manual = r"C:\Users\anita\Desktop\IA\Manual"
print(f"Directoria da segmentação manual: {pasta_segmentacao_manual}\n")

pasta_segmentacao_IA = r"C:\Users\anita\Desktop\IA\Automático"
print(f"Directoria da segmentação automática: {pasta_segmentacao_IA}\n")

#O nosso objetivo foi calcular o valor d Dice para todas as segmentações ao mesmo tempo
#de modo a que o código fique mais otimizado e menos extenso

#Lista de ficheiros de segmentação manual (.nii) na pasta
ficheiros_manual = [f for f in os.listdir(pasta_segmentacao_manual) if f.endswith('.nii')]
print("Ficheiros manuais encontrados:", ficheiros_manual, "\n")

resultados = []  

for ficheiro_manual in ficheiros_manual:
    caminho_manual = os.path.join(pasta_segmentacao_manual, ficheiro_manual)

    #Nome esperado da segmentação automática correspondente
    ficheiro_auto = "segmentation_prostate_" + ficheiro_manual
    caminho_automatica = os.path.join(pasta_segmentacao_IA, ficheiro_auto)

    #Carregar as segmentações
    seg_manual = nib.load(caminho_manual).get_fdata()
    seg_automatica = nib.load(caminho_automatica).get_fdata()

    #Binarizar
    seg_manual = (seg_manual > 0).astype(np.uint8)
    seg_automatica = (seg_automatica > 0).astype(np.uint8)

    #Cálculo do Dice
    intersecao = np.logical_and(seg_manual, seg_automatica).sum()
    dice = (2 * intersecao) / (seg_manual.sum() + seg_automatica.sum())

    #Guardar resultado estruturado
    resultados.append({
        "manual": ficheiro_manual,
        "automatico": ficheiro_auto,
        "dice": dice
    })

    print(f"Manual: {ficheiro_manual:10} | Automática: {ficheiro_auto:35} | Dice = {dice:.3f}")

#Novamente, aqui quisemos otimar o código e fazer a visualização de todas as segmentações ao mesmo
#tempo sem ter que fazer cada umaindividualmente

#A pasta contém ficheiros como: prostate_11.nii, prostate_22.nii, etc.
pasta_imagens = r"C:\Users\anita\datasets\Task05_Prostate\Task05_Prostate\imagesTs"

#Escolher qual a segmentação que queremos visualizar
ficheiro_manual = "33.nii"   #mudar para "15.nii", "22.nii", etc.

#Extrair ID (ex.: "11")
id_num = ficheiro_manual.replace(".nii", "")

#Encontrar automaticamente a RM correspondente dentro de imagesTs
ficheiros_rm = os.listdir(pasta_imagens)

#Procurar ficheiros que comecem por "prostate_<id_num>"
candidatos = [f for f in ficheiros_rm if f.startswith(f"prostate_{id_num}")]

#Escolher o ficheiro correto
ficheiro_rm = candidatos[0]

#Construir nome da segmentação automática correspondente
ficheiro_ia = f"segmentation_prostate_{id_num}.nii"

#Construir caminhos completos
caminho_rm = os.path.join(pasta_imagens, ficheiro_rm)
caminho_manual = os.path.join(pasta_segmentacao_manual, ficheiro_manual)
caminho_ia = os.path.join(pasta_segmentacao_IA, ficheiro_ia)

#Carregar dados
rm = nib.load(caminho_rm).get_fdata()
seg_manual = nib.load(caminho_manual).get_fdata()
seg_ia = nib.load(caminho_ia).get_fdata()

#A RM pode ter 4D (ex.: 2 canais x X x Y x Z)
#Vamos reduzir para 3D escolhendo apenas o primeiro canal
if rm.ndim == 4:
    # caso típico do Task05_Prostate: (2, X, Y, Z)
    if rm.shape[0] <= 4:          #canais na primeira dimensão
        rm = rm[0, ...]          #fica (X, Y, Z)
    else:                         #canais possivelmente na última
        rm = rm[..., 0]          #fica (X, Y, Z)

# Binarizar máscaras
seg_manual = (seg_manual > 0).astype(np.uint8)
seg_ia = (seg_ia > 0).astype(np.uint8)


#Selecionar slice axial central
slice_z = seg_manual.shape[2] // 2
rm_slice = rm[:, :, slice_z]
manual_slice = seg_manual[:, :, slice_z]
ia_slice = seg_ia[:, :, slice_z]

#Plots
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(rm_slice.T, cmap="gray")
plt.title("RM original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(rm_slice.T, cmap="gray")
plt.imshow(manual_slice.T, alpha=0.4)
plt.title("Segmentação Manual")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(rm_slice.T, cmap="gray")
plt.imshow(ia_slice.T, alpha=0.4)
plt.title("Segmentação IA")
plt.axis("off")

plt.suptitle(f"Comparação visual – caso {id_num}", fontsize=14)
plt.tight_layout()
plt.show()